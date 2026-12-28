"""Rebuild, compare and independently verify in a fresh temporary directory."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

here = Path(__file__).resolve().parent
reference = here/"results"

def run(*args):
    subprocess.run([sys.executable, *args], check=True, cwd=here)


def main():
    run("-m", "unittest", "-v", "test_model")
    with TemporaryDirectory() as d:
        run("study.py", "--out", d)
        run("display.py", d)
        run("verify.py", d)
        run("check_display.py", d)
        generated = Path(d)
        if {p.name for p in generated.iterdir()} != {p.name for p in reference.iterdir()}:
            raise SystemExit("Unexpected file list")
        for p in sorted(reference.iterdir()):
            if p.read_bytes() != (generated/p.name).read_bytes():
                if p.suffix==".pdf":
                    print("Rendering bytes differ. Check fonts and software versions:",p.name)
                else:
                    raise SystemExit("Output mismatch: "+p.name)
        print("PASS  All CSV files and LaTeX rows match the release byte for byte")


if __name__ == "__main__":
    main()
