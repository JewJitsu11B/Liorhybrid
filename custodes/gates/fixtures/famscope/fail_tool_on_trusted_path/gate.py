import subprocess
subprocess.run(["drat-trim", "in.cnf", "in.drat", "-L", "out.lrat"], check=True)
