"""Download portable Parquet copies of the Table 3 benchmarks on a connected host."""
import argparse
from pathlib import Path

# Keep the dataset cards. Their YAML selects the files for each named configuration.
REPOS = ("baber/piqa", "Rowan/hellaswag", "allenai/winogrande", "EleutherAI/lambada_openai",
         "allenai/ai2_arc", "hails/mmlu_no_train")


def main():
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="copy this whole directory to the evaluation host")
    args = parser.parse_args()
    root = args.directory.resolve()
    for repo in REPOS:
        dest = root / repo
        print(f"Preparing {repo} in {dest}", flush=True)
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=dest,
                          allow_patterns=["README.md", "*.parquet"])
        if not any(dest.rglob("*.parquet")) or (repo != "baber/piqa" and not (dest / "README.md").is_file()):
            raise RuntimeError(f"Incomplete dataset in {dest}. Check Hub connectivity and rerun this command.")
    print(f"Ready for evaluation with --benchmark-data-dir {root}")


if __name__ == "__main__":
    main()
