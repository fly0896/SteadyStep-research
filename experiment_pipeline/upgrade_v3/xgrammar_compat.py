"""Windows Unicode-path bridge; original wheel DLL bytes remain unchanged."""
import ctypes,importlib.metadata,os,shutil,tempfile
from pathlib import Path
_HANDLES=[]
def load():
    if os.name=='nt':
        import tvm_ffi.libinfo as info
        original=info._find_library_by_basename
        def find(package,target_name,extra_lib_paths=None,**kwargs):
            p=original(package,target_name,extra_lib_paths,**kwargs)
            if package=='xgrammar' and not str(p).isascii():
                # TVM's LoadLibraryA cannot open this project's Chinese directory.
                folder=Path(tempfile.gettempdir())/('public_health_xgrammar_'+importlib.metadata.version('xgrammar').replace('.','_'));folder.mkdir(exist_ok=True)
                q=folder/p.name
                if not q.exists() or q.read_bytes()!=p.read_bytes():shutil.copy2(p,q)
                tvm=original('apache-tvm-ffi','tvm_ffi');_HANDLES.append(ctypes.WinDLL(str(tvm)))
                return q
            return p
        info._find_library_by_basename=find
    import xgrammar
    if os.name=='nt':
        original_apply=xgrammar.apply_token_bitmask_inplace
        def apply(logits,bitmask,vocab_size=None,indices=None,backend='auto'):
            return original_apply(logits,bitmask,vocab_size=vocab_size,indices=indices,backend='torch_native' if backend=='auto' else backend)
        xgrammar.apply_token_bitmask_inplace=apply
    return xgrammar
