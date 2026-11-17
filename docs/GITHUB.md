# Publish privately

Extract the archive and enter the `MotionX` directory. On macOS, install GitHub CLI if needed:

```bash
brew install gh
gh auth login --hostname github.com --git-protocol https --web
bash scripts/publish_private.sh
```

The script prints the actual repository URL only after a successful push. It checks that the destination is private. It will stop instead of changing an existing public repository, overwriting an unrelated remote or forcing a push.

To choose another authorized owner or repository name:

```bash
bash scripts/publish_private.sh OWNER/MotionX
```

To share the repository, open its Settings page and invite collaborators. Share the printed repository URL after they accept. A private GitHub repository is not an anonymous review link; use the review venue's approved anonymized artifact mechanism when required. Do not put access tokens in the repository or paste them into chat.

The source archive excludes pretrained weights, the 15K checkpoint, images, metrics outputs, SSH credentials and cluster deployment scripts. Uploading the code does not upload these assets.
