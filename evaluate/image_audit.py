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


def _fit_weights(tree):
    """Local mixture priors. Only the fit helper's numeric initialization and posterior counts qualify."""
    for cls in (n for n in ast.walk(tree) if isinstance(n,ast.ClassDef)):
        methods={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
        if not {'fit','_learn','_set_distribution'} <= methods.keys():
            continue
        learn, setter = methods['_learn'], methods['_set_distribution']
        if [a.arg for a in setter.args.args]!=['self','model','means','var','weights']:
            continue
        def calls(fn, name):
            return [n for n in ast.walk(fn) if isinstance(n,ast.Call) and ast.unparse(n.func)=='self.'+name]
        if not calls(methods['fit'],'_learn') or len(calls(cls,'_learn'))!=len(calls(methods['fit'],'_learn')):
            continue
        uses=calls(learn,'_set_distribution')
        if not uses or len(uses)!=len(calls(cls,'_set_distribution')):
            continue
        def values(name):
            return [ast.unparse(n.value) for n in ast.walk(learn) if isinstance(n,ast.Assign) and any(ast.unparse(t)==name for t in n.targets)]
        if values('model')!=['dict(offset=offset, proj=proj)'] or values('count')!=['q.sum(0).clamp_min_(1e-05)'] or values('q')!=['self._posterior(x, model)']:
            continue
        if any(len(c.args)!=4 or ast.unparse(c.args[0])!='model' or ast.unparse(c.args[3]) not in ('x.new_full((k,), 1 / k)','count / count.sum()') for c in uses):
            continue
        if any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store) and n.id in ('model','weights') for n in ast.walk(setter)):
            continue
        for c in ast.walk(setter):
            if isinstance(c,ast.Call) and ast.unparse(c.func)=='model.update':
                yield from (kw for kw in c.keywords if kw.arg=='weights' and ast.unparse(kw.value)=='weights')


def _local_copies(tree):
    """Recognize snapshots of this fit. File and network operations remain denied."""
    def calls(node,name):
        return [x for x in ast.walk(node) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr==name]
    def snapshot(x):
        return isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='state_dict' and not x.args and not x.keywords
    def ident(fn):
        return fn.attr if isinstance(fn,ast.Attribute) else fn.id if isinstance(fn,ast.Name) else ''
    helpers=set()
    for f in ast.walk(tree):
        if not isinstance(f,ast.FunctionDef):continue
        for r in ast.walk(f):
            if isinstance(r,ast.Return) and isinstance(r.value,ast.DictComp) and calls(r,'state_dict'):
                helpers.add(f.name)
    allowed=set()
    for f in ast.walk(tree):
        if not isinstance(f,ast.FunctionDef):continue
        known=set()
        for node in sorted((x for x in ast.walk(f) if isinstance(x,(ast.Assign,ast.Call))),key=lambda x:x.lineno):
            if isinstance(node,ast.Assign):
                value=node.value
                name=ident(node.targets[0])
                if not name:continue
                good=snapshot(value) or (isinstance(value,ast.Name) and value.id in known)
                if isinstance(value,ast.Call) and ident(value.func) in helpers:good=True
                if isinstance(value,ast.DictComp):
                    good=any(snapshot(it.func.value) or ident(it.func.value) in known for it in calls(value,'items'))
                if good:known.add(name)
                elif not isinstance(value,ast.Constant) or value.value is not None:known.discard(name)
            elif isinstance(node.func,ast.Attribute) and node.func.attr=='load_state_dict' and len(node.args)==1 and all(k.arg=='strict' and isinstance(k.value,ast.Constant) for k in node.keywords):
                arg=node.args[0]
                if snapshot(arg) or (isinstance(arg,ast.Name) and arg.id in known):allowed.add(node.func)
    # Three reviewed training helpers return snapshots in a tuple, a record or a list.
    train=next((fn for fn in ast.walk(tree) if isinstance(fn,ast.FunctionDef) and fn.name=='_train'),None)
    if train and helpers:
        body=ast.unparse(train)
        text=ast.unparse(tree)
        best=any('best_state = self.'+h+'(' in body for h in helpers)
        for call in calls(tree,'load_state_dict'):
            if len(call.args)!=1:continue
            arg=ast.unparse(call.args[0])
            if best and arg=='best_state' and 'return (best_state, best_epoch, completed)' in body and 'best_state, selected_epochs, completed = self._train(' in text:
                allowed.add(call.func)
            if best and arg=="result['state']" and "'state': best_state" in body and 'result = self._train(' in text:
                allowed.add(call.func)
            if arg=='state' and 'snapshots.append(self._snapshot(model))' in body and 'return (transform, neighborhood, model, snapshots)' in body and 'for i, state in enumerate(states)' in text and 'transform, neighborhood, model, states = trained' in text:
                allowed.add(call.func)
    return allowed

def _check_word_cache(tree):
    """Only single-token dictionary index lookups may use lru_cache."""
    allowed=set()
    for f in ast.walk(tree):
        if not isinstance(f,ast.FunctionDef):continue
        decorators=[d for d in f.decorator_list if isinstance(d,ast.Call) and isinstance(d.func,ast.Name) and d.func.id=='lru_cache']
        if not decorators:continue
        # Token normalization before indexing. No sample, learned feature or score lookup.
        if (f.name=='_stem' and [x.arg for x in f.args.args]==['word']
            and all(x.id in {'word','n','len','min','str','lru_cache'} for x in ast.walk(f) if isinstance(x,ast.Name))
            and all(x.attr in {'isalpha','isdigit','endswith'} for x in ast.walk(f) if isinstance(x,ast.Attribute))
            and all(ast.unparse(x.value) in ('word',"'num' + str(min(n, 5))") for x in ast.walk(f) if isinstance(x,ast.Return))):
            allowed.update(d.func for d in decorators)
            continue
        if len(f.args.args)!=1 or f.args.args[0].arg not in ('word','token','subword','piece') or len(f.body)!=1 or not isinstance(f.body[0],ast.Return):
            raise ValueError('Only word index caching is allowed')
        expr=f.body[0].value
        def index(v):
            if isinstance(v,ast.BinOp) and isinstance(v.op,ast.Add):return index(v.left) and index(v.right)
            if isinstance(v,ast.Tuple):return all(index(i) for i in v.elts)
            if isinstance(v,ast.Call) and isinstance(v.func,ast.Name) and v.func.id=='tuple' and len(v.args)==1 and isinstance(v.args[0],ast.GeneratorExp):
                return index(v.args[0].elt)
            return (isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute) and v.func.attr=='get'
                    and isinstance(v.func.value,ast.Name) and v.func.value.id in ('word_vocab','vocab','subword_vocab','word_to_idx','token_to_id')
                    and len(v.args)==2 and isinstance(v.args[0],ast.Name) and v.args[0].id in (f.args.args[0].arg,'part','piece')
                    and isinstance(v.args[1],ast.Constant) and type(v.args[1].value) is int)
        if not index(expr):raise ValueError('Cache return must be word indices')
        allowed.update(d.func for d in decorators)
    for x in ast.walk(tree):
        if (isinstance(x,ast.Name) and x.id=='lru_cache' and x not in allowed) or (isinstance(x,ast.Attribute) and x.attr=='lru_cache') or (isinstance(x,ast.alias) and x.name=='lru_cache' and x.asname):
            raise ValueError('Unverified cache')


def check_source(source, route):
    if route not in ("nn", "non_nn"):
        raise ValueError("Unknown route")
    allowed = NUMERIC | ({"torch", "torchvision", "os"} if route == "nn" else {"torch", "cupy"})
    denied = FORBIDDEN | (NEURAL if route == "non_nn" else set())
    tree = ast.parse(source)
    local_features = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
                      and isinstance(n.ctx, ast.Store) and n.id in {"system", "grad"}}
    block_weights = {kw for call in ast.walk(tree) if isinstance(call, ast.Call)
                     and isinstance(call.func, ast.Name) and call.func.id == "dict"
                     for kw in call.keywords if kw.arg == "weights" and isinstance(kw.value, ast.Tuple)
                     and all(isinstance(v, ast.Constant) and type(v.value) in (float, int) for v in kw.value.elts)}
    numpy_names = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import)
                   for a in n.names if a.name == "numpy"}
    block_weights.update(kw for call in ast.walk(tree) if isinstance(call, ast.Call)
                         and isinstance(call.func, ast.Attribute) and call.func.attr == "bincount"
                         and isinstance(call.func.value, ast.Name) and call.func.value.id in numpy_names
                         for kw in call.keywords if kw.arg == "weights")
    block_weights.update(_fit_weights(tree))
    copies=_local_copies(tree) if route=='nn' else set()
    _check_word_cache(tree)
    # Reviewed local co-occurrence SVD. Keep other embedding loaders denied.
    if route=='nn' and 'from_pretrained' in source:
        functions={fn.name:ast.unparse(fn) for fn in ast.walk(tree) if isinstance(fn,ast.FunctionDef)}
        if ('randomized_svd(counts,' in functions.get('_distributional_vectors','')
            and 'vectors = _distributional_vectors(rows,' in functions.get('fit','')
            and '_NewsEncoder(vectors)' in functions['fit']):
            copies.update(c.func for c in ast.walk(tree) if isinstance(c,ast.Call)
                          and ast.unparse(c.func)=='nn.Embedding.from_pretrained'
                          and len(c.args)==1 and ast.unparse(c.args[0])=='torch.from_numpy(vectors.copy())')
        # Tables produced in fit by the local training stage.
        fit=functions.get('fit','')
        if '_pretrain(' in fit and '_pretrain' in functions and '.backward(' in functions['_pretrain']:
            for c in ast.walk(tree):
                if not isinstance(c,ast.Call) or ast.unparse(c.func)!='nn.Embedding.from_pretrained' or len(c.args)!=1:continue
                arg=ast.unparse(c.args[0])
                if any(arg in (n,n+'.clone()',n+'.detach().clone()') and (n+' = self._pretrain(' in fit or n+' = _pretrain(' in fit) for n in ('initial','pretrained')):
                    copies.add(c.func)
                if arg=='table' and 'table = torch.cat([self(ids)' in functions.get('materialize',''):
                    copies.add(c.func)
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
            # Local matrix and image derivatives. Attributes and imports stay denied.
            if isinstance(node, ast.Name) and name in local_features:
                continue
            if isinstance(node, ast.Name) and name == "eval":
                raise ValueError("Dynamic evaluation prohibited")
            if name == "inference_mode" and isinstance(node, ast.Attribute):
                continue
            if name in denied or name.endswith("_Weights"):
                raise ValueError(f"Disallowed operation {name}")
        if route == "non_nn" and isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "inference_mode" and (node.args or node.keywords):
                raise ValueError("Cannot override inference mode")
        if isinstance(node, ast.keyword) and node not in block_weights:
            if node.arg in ("weights", "pretrained") and not (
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
