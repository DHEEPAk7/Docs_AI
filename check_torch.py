import importlib,traceback

try:
    t = importlib.import_module('torch')
    print('torch=='+t.__version__)
    print('cuda_available='+str(t.cuda.is_available()))
    print('cuda_version='+str(t.version.cuda))
except Exception:
    traceback.print_exc()
