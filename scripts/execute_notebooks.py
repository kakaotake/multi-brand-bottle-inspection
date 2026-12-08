"""Execute notebooks with the current Python; training/evaluation flags stay explicit."""
import argparse
import os
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from src.utils import ROOT


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--numbers",nargs="+",default=["01","02","03","04","05","06"])
    args=p.parse_args()
    for key,folder in (("IPYTHONDIR","ipython"),("JUPYTER_CONFIG_DIR","jupyter"),("JUPYTER_RUNTIME_DIR","jupyter/runtime")):
        destination=ROOT/".cache"/folder
        destination.mkdir(parents=True,exist_ok=True)
        os.environ.setdefault(key,str(destination))
    for number in args.numbers:
        path=next((ROOT/"notebooks").glob(number+"_*.ipynb"))
        notebook=nbformat.read(path,as_version=4)
        manager=KernelManager(kernel_name="python3")
        manager.kernel_spec.argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"]
        try:
            NotebookClient(notebook,km=manager,timeout=1200,resources={"metadata":{"path":str(ROOT)}}).execute()
            nbformat.write(notebook,path)
            print("Executed",path.name,flush=True)
        finally:
            if manager.has_kernel: manager.shutdown_kernel(now=True)


if __name__=="__main__": main()
