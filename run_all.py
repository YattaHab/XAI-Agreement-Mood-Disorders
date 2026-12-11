import subprocess
import sys
import time

SCRIPTS = [
    "01_main_agreement.py",               # must run first: 02 reads its output
    "02_null_excess.py",
    "03_performance_vs_consistency.py",
    "04_per_class_agreement.py",
    "05_rules_vs_explanations.py",
    "make_paper_outputs.py",
]

if __name__ == "__main__":
    for script in SCRIPTS:
        print(f"\n##### {script}", flush=True)
        start = time.time()
        subprocess.run([sys.executable, script], check=True)
        print(f"##### {script} finished in {time.time() - start:.0f}s", flush=True)
