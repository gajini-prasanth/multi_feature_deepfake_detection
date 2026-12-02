# Dataset acquisition and training setup

Updated: 2026-12-02

## Important: datasets are not committed to this Git repository
These benchmarks are large and have separate dataset terms. Keep downloaded videos and images outside Git history. The repository should contain download instructions, scripts, manifests, and checksums only. Do not push raw datasets, extracted frames, access links, cookies, or private tokens.

## 1. GenImage (Track A)

Official project repository: https://github.com/GenImage-Dataset/GenImage
Official dataset Google Drive folder (linked by the project README): https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS?usp=sharing
Official homepage: https://genimage-dataset.github.io/
License: the official repository states CC BY-NC-SA 4.0 plus dataset terms, for non-commercial academic research and publication only. Review the terms before downloading or using.

The official README describes a million-scale dataset and generator folders containing train/val with ai and nature subfolders. It also explains combining generator folders into a common imagenet_ai structure. Do not download the full dataset without checking free disk space first.

Recommended local target:
datasets/genimage/

After extracting, preserve the generator-specific folders and create a manifest. Convert to this project's expected real/fake train/val layout using a documented mapping:
- nature -> real (label 0)
- ai -> fake (label 1)

Do not merge train, validation, and test files together. Do not place test images in training folders. Preserve generator identity in metadata for cross-generator evaluation.

Optional alternative source: Harvard Dataverse record https://doi.org/10.7910/DVN/AKDIHF describes a GenImage download script and added metadata. Verify its exact version, provenance, terms, and equivalence to the official benchmark before substituting it for the original.

## 2. Celeb-DF v2 (Track B cross-dataset evaluation)

Official project page: https://github.com/yuezunli/celeb-deepfakeforensics
Official dataset page: https://cse.buffalo.edu/~siweilyu/celeb-deepfakeforensics

The official repository requires users to complete its Google or Tencent access form. The download link is sent after acceptance. Do not use unofficial mirrors or scrape private shared links. Do not bypass the access process.

Official structure described by the authors:
- Celeb-real: 590 original videos
- YouTube-real: 300 additional real videos
- Celeb-synthesis: 5,639 synthesized videos
- List_of_testing_videos.txt: 518 listed test videos

Store the authorized archive locally under datasets/celebdf/raw/. Preserve the authors' original list files and split definitions. Extract frames only after checking the project's video-to-frame preprocessing and ensuring source-video-level split separation.

## 3. Recommended download workflow

1. Confirm the user has accepted each dataset's terms.
2. Check free disk space. GenImage can require tens to hundreds of GB depending on subset/full release. Celeb-DF includes thousands of videos and extracted frames need additional space.
3. Download the official GenImage archive from the linked official Drive folder to a local data volume.
4. Request Celeb-DF v2 access through the official form. Download only after receiving authorized access.
5. Keep archives in datasets/downloads/ and extract to datasets/genimage/raw/ and datasets/celebdf/raw/.
6. Run the repository dataset inspection/manifest tool. Record source URL, version, archive filename, SHA-256, class counts, video counts, frame counts, and license acknowledgement date.
7. Convert data into the exact folder layout expected by the loaders. Do not silently change labels or splits.
8. Run duplicate and leakage checks. For Celeb-DF, split by source video identity, never by individual extracted frame.
9. Run a small data-loader smoke test before training.

## 4. Expected project-ready layout

datasets/
  genimage/
    train/real/
    train/fake/
    val/real/
    val/fake/
    test/real/
    test/fake/
    manifests/
  celebdf/
    raw/
    frames/
    manifests/

Note: this layout is a project-prepared derivative. Preserve original archives and source split metadata separately.

## 5. Git safety

Ensure .gitignore excludes at least:
- datasets/
- *.zip
- *.7z
- *.rar
- *.tar
- *.tar.gz
- *.mp4
- *.avi
- *.mov
- checkpoints/
- *.pt
- *.pth

Never use git add -f for dataset files. Never upload private dataset download URLs or credentials.

## 6. Training gate

Do not launch long training until all checks pass:
- GenImage train and validation contain both classes and have nonzero counts.
- GenImage test is separate and untouched during model selection.
- Celeb-DF authorization is documented and the raw source files match the expected dataset.
- Train/validation/test video IDs are disjoint where video metadata is available.
- Dataset manifests and hashes are saved.
- CUDA is available and enough GPU memory is free.
- Checkpoint directories are unique for track, seed, and experiment.

GenImage and Celeb-DF are separate tasks. Do not combine them into one binary dataset without an explicit experiment design.