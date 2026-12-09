import datasets
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from lm_eval.api.task import ConfigurableTask


class MMLUContinuation(ConfigurableTask):
    def __init__(self, config):
        super().__init__(config={k: v for k, v in config.items() if k != "class"})

    def download(self, dataset_kwargs=None):
        # Fetch the published shards directly. The pinned revision lets the Hub
        # reuse cached files without probing for the absent mmlu_no_train.py.
        files = {}
        for split in ("test", "validation", "dev"):
            try:
                files[split] = hf_hub_download(
                    self.DATASET_PATH,
                    f"{self.DATASET_NAME}/{split}-00000-of-00001.parquet",
                    repo_type="dataset",
                    revision="b2e1ec9aa795adafe68e8e983248dbd4b52a1c60",
                    local_files_only=datasets.config.HF_HUB_OFFLINE,
                )
            except LocalEntryNotFoundError:
                if not datasets.config.HF_HUB_OFFLINE:
                    raise
                # Older offline runs may have only the prepared Datasets cache.
                return super().download(dataset_kwargs)
        self.dataset = datasets.DatasetDict.from_parquet(files, **(dataset_kwargs or {}))
