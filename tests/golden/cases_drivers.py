"""Golden cases: sweep and QM9 commands on fixtures, the offline embed golden (amendment A4), the intrinsic-dimension
goldens at OMP_NUM_THREADS=8 (P1 review M5), the molecule battery from the job builder (rr --guard refit), and the
resolved __file__-relative default paths (spec 4.2 step 2)."""
from case_model import D, Case, S

OMP8 = {"OMP_NUM_THREADS": "8"}
MOL_D = ("--manifest", "{ce}/molecules.yaml", "--d-file", "{ce}/data/qm9/molecules_d.json")

CASES = (
    Case("embed_offline", "local", (S("run", "PY", f"{D}/embed_offline.py", "--tree", "{tree}", "--out", "{case}/embed",
                                      "--work", "{case}/_env/embed_work"),),
         ("{case}/embed/embed_driver.json", "{case}/embed/hf/molecules/toy_a.parquet", "{case}/embed/hf/molecules/toy_b.json")),
    Case("default_paths", "local", (S("run", "PY", f"{D}/default_paths.py", "--tree", "{tree}", stdout=True,
                                      env={"EFFDIM_CACHE_DIR": None, "EFFDIM_09_OUTPUT_ROOT": None}),),
         ("{case}/stdout/run.txt",)),
    Case("intrinsic_dim", "local", (S("run", "PY", "-m", "sweep.intrinsic_dim", "--manifest", "{inputs}/molecules_id.yaml",
                                      "--root", "{fx}/qm9root", "--out", "{case}/molecules_d.json", env=OMP8),),
         ("{case}/molecules_d.json",)),
    # the synthetic check reproduces the committed data/qm9/id_synthetic.json only at OMP_NUM_THREADS=8
    Case("intrinsic_synthetic", "local", (
        S("run", "PY", "-m", "sweep.intrinsic_dim", "--synthetic", "--out", "{case}/id_synthetic.json", env=OMP8),
        S("same_as_committed", "@cmp", "{case}/id_synthetic.json", "{ce}/data/qm9/id_synthetic.json")),
         ("{case}/id_synthetic.json",)),
    Case("duplicates", "local", (S("run", "PY", "-m", "sweep.embedding_duplicates", "--manifest",
                                   "{inputs}/molecules_id.yaml", "--root", "{fx}/qm9root", "--out", "{case}/dups.json"),),
         ("{case}/dups.json",)),
    # the molecule battery as sweep.jobs.build_jobs writes it, on CPU (rr guard in refit mode): test_qm9_e2e's toy
    Case("qm9_battery_toy", "local", (S("run", "PY", f"{D}/qm9_battery.py", "--tree", "{tree}", "--out", "{case}/out"),),
         tuple(f"{{case}}/out/root/records/scaling__toy__{s}.jsonl" for s in ("main_xfit", "cf", "robust"))
         + ("{case}/out/root/arrays/scaling__toy__thin.npz", "{case}/out/jobs.json")),
    Case("sweep_jobs", "local", (
        S("galaxy_list", "PY", "-m", "sweep.jobs", "--root", "{case}/root", "--list", stdout=True),
        S("molecule_list", "PY", "-m", "sweep.jobs", "--root", "{case}/root", *MOL_D, "--list", stdout=True),
        S("galaxy_queue", "PY", "-m", "sweep.run_queue", "--root", "{case}/root", "--gpus", "0,1", "--threads", "3",
          "--dry-run", stdout=True),
        S("molecule_queue", "PY", "-m", "sweep.run_queue", "--root", "{case}/root", "--gpus", "0", "--threads", "3", *MOL_D,
          "--dry-run", stdout=True)),
         ("{case}/stdout/galaxy_list.txt", "{case}/stdout/molecule_list.txt", "{case}/stdout/galaxy_queue.txt",
          "{case}/stdout/molecule_queue.txt")),
)
