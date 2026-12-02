"""Clone UVDoc (MIT, github.com/tanguymagne/UVDoc) at the commit used in our experiments."""
import os
import subprocess

COMMIT = "4c9b82b"
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "UVDoc")
if not os.path.isdir(dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    subprocess.check_call(["git", "clone", "https://github.com/tanguymagne/UVDoc", dst])
subprocess.check_call(["git", "-C", dst, "checkout", COMMIT])
print("ready:", os.path.exists(os.path.join(dst, "model", "best_model.pkl")))
