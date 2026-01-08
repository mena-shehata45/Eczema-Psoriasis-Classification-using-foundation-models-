from huggingface_hub import snapshot_download

local_dir = snapshot_download(
    repo_id="prov-gigapath/prov-gigapath",
    local_dir="./models/gigapath_snapshot",
    local_dir_use_symlinks=False,
    resume_download=True,
)

print("Downloaded to:", local_dir)
