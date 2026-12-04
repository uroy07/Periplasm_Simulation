N = 1000
name = "A"

with open("coords.pdb", "w") as f:
    for i in range(1, N + 1):
        f.write(f"ATOM  {i:5d} {'COM':<4s} {name:<4s} {1:4d}    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}\n")
    f.write("END\n")