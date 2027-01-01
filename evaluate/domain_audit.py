"""Cooperative candidate checks, not a sandbox. Run one evaluation per process."""
import ast
import sys
from contextlib import contextmanager
from contextvars import ContextVar

_active = ContextVar("candidate_route", default=None)
NUMERIC = {"time", "numpy", "scipy", "sklearn", "math", "collections", "itertools", "functools"}
FORBIDDEN = {"open", "load", "loadtxt", "fromfile", "genfromtxt", "memmap", "load_state_dict",
             "load_state_dict_from_url", "datasets", "hub", "urlopen", "system", "popen",
             "exec", "__import__", "get_file", "get_weight", "getattr", "vars", "globals", "compile", "read_csv", "from_pretrained"}
NEURAL = {"nn", "Parameter", "enable_grad", "set_grad_enabled", "requires_grad_", "inference_mode", "_C", "jit", "__dict__", "_set_grad_enabled", "gradient_descent","autograd", "backward", "requires_grad", "Module", "optim", "grad", "neural_network",
          "MLPClassifier", "MLPRegressor"}


def check_source(source, route):
    if route not in ("nn", "non_nn"):
        raise ValueError("Unknown route")
    allowed = NUMERIC | ({"torch", "torchvision", "os"} if route == "nn" else {"torch", "cupy"})
    denied = FORBIDDEN | (NEURAL if route == "non_nn" else set())
    tree = ast.parse(source)
    # NN candidates initialize an EMA clone directly from the in-memory model.
    copies = {call.func for call in ast.walk(tree) if route == "nn" and isinstance(call, ast.Call)
              and isinstance(call.func, ast.Attribute) and call.func.attr == "load_state_dict"
              and len(call.args) == 1 and not call.keywords and isinstance(call.args[0], ast.Call)
              and isinstance(call.args[0].func, ast.Attribute) and call.args[0].func.attr == "state_dict"
              and not call.args[0].args and not call.args[0].keywords}
    histogram_weights = {k for call in ast.walk(tree) if isinstance(call, ast.Call)
                         and isinstance(call.func, ast.Attribute) and call.func.attr=="bincount"
                         and isinstance(call.func.value,ast.Name) and call.func.value.id in ("np","numpy")
                         for k in call.keywords if k.arg=="weights"}
    for node in ast.walk(tree):
        if node in copies:
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for module in modules:
                if module.split(".")[0] not in allowed or denied.intersection(module.split(".")):
                    raise ValueError(f"Disallowed import {module}")
            if any(a.name in denied for a in node.names):
                raise ValueError("Disallowed imported symbol")
        if isinstance(node, (ast.Attribute, ast.Name)):
            name = node.attr if isinstance(node, ast.Attribute) else node.id
            if isinstance(node, ast.Name) and name == "eval":
                raise ValueError("Dynamic evaluation prohibited")
            if name == "inference_mode" and isinstance(node, ast.Attribute):
                continue
            if name in denied or name.endswith("_Weights"):
                raise ValueError(f"Disallowed operation {name}")
        if route == "non_nn" and isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "inference_mode" and (node.args or node.keywords):
                raise ValueError("Cannot override inference mode")
        if isinstance(node, ast.keyword):
            if node not in histogram_weights and node.arg in ("weights", "pretrained") and not (
                isinstance(node.value, ast.Constant) and node.value.value in (None, False)
            ):
                raise ValueError("Pretrained weights prohibited")
            if route == "non_nn" and node.arg == "requires_grad" and not (isinstance(node.value, ast.Constant) and node.value.value is False):
                raise ValueError("Autograd prohibited")


def _audit(event, args):
    route = _active.get()
    if not route:
        return
    if event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn", "os.posix_spawn",
                         "os.fork", "os.system")):
        raise PermissionError(event)
    if event == "open":
        path = str(args[0])
        if not path.endswith((".py", ".pyc", ".so")) and not path.startswith("/proc/"):
            raise PermissionError(f"External file {path}")

sys.addaudithook(_audit)

@contextmanager
def guarded(route):
    import torch
    from torch.overrides import TorchFunctionMode
    from contextlib import ExitStack
    from unittest.mock import patch

    class NoGrad(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if torch.is_grad_enabled() or not torch.is_inference_mode_enabled():
                raise PermissionError("Gradient mode changed")
            if func.__name__ in {"backward", "requires_grad_", "grad"}:
                raise PermissionError("Autograd operation")
            result = func(*args, **(kwargs or {}))
            for item in result if isinstance(result, (tuple, list)) else (result,):
                if torch.is_tensor(item) and (item.requires_grad or item.grad_fn is not None):
                    raise PermissionError("Gradient tensor")
            return result

    def denied(*args, **kwargs):
        raise PermissionError("Neural or gradient operation")

    token = _active.set(route)
    try:
        with ExitStack() as stack:
            if route == "non_nn":
                stack.enter_context(torch.inference_mode())
                stack.enter_context(NoGrad())
                for owner, name in ((torch, "enable_grad"),
                                    (torch.nn.Module, "__init__"), (torch.optim.Optimizer, "__init__"),
                                    (torch.autograd, "grad"), (torch.Tensor, "backward")):
                    stack.enter_context(patch.object(owner, name, denied))
            yield
            if route == "non_nn" and (torch.is_grad_enabled() or not torch.is_inference_mode_enabled()):
                raise PermissionError("Gradient mode changed")
    finally:
        _active.reset(token)
