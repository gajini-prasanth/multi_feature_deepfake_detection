# Training improvement plan (research branch)

## Scope
This branch hardens the training workflow before long GPU runs. It does not claim improved model accuracy. Preserve the three-stream architecture and paper hyperparameters unless an experiment explicitly tests a change.

## Confirmed repository observations (2026-12-02)
- Track A training builds an 80/20 random split from one folder. It does not create an independent held-out test set.
- Track B accepts separate train and validation folders.
- Both training scripts use the shared configured checkpoint directory, so Track A and Track B can collide.
- Trainer records only loss and accuracy, selects best checkpoint by validation loss, and saves history from only the current fit call.
- Resume restores model, optimizer, scheduler, epoch, and best validation loss, but not RNG states, AMP scaler state, or full accumulated history.
- Track A script exposes --resume but not --lr or --seed, despite the execution guide showing those flags.
- Track B likewise has no seed / learning-rate CLI options.
- The project audit and readiness report say GenImage and Celeb-DF v2 are missing and local PyTorch is CPU-only. FaceForensics++ train/validation folders are present.

## Required implementation work
1. Add explicit --seed, --lr, --checkpoint-dir, --patience, and --test-dir controls to both training entry points. Keep defaults aligned with configs/config.yaml.
2. Make Track A require explicit train/validation folders by default, or add a deterministic stratified split command that writes a manifest. Never randomly split by image after the run starts without recording exact file lists.
3. Prevent leakage in video datasets. Where source-video IDs are available, split by source video, not extracted frames. Add a validator that detects duplicate paths and exact duplicate hashes across train/val/test.
4. Use separate run directories, e.g. checkpoints/track_a/<fusion>_seed<seed>/ and checkpoints/track_b/<fusion>_seed<seed>/.
5. Extend Trainer checkpoint to include Python, NumPy, Torch CPU and CUDA RNG state, AMP GradScaler state, current epoch, best metric, optimizer, scheduler, model, and full history. Restore all on resume. Save atomically using a temporary file + replace.
6. Accumulate validation logits and labels each epoch. Record loss, accuracy, precision, recall, F1, ROC-AUC, average precision, sensitivity, specificity, confusion matrix, and current learning rate. Handle a one-class validation split without crashing and record undefined AUC as null.
7. Continue to select checkpoints using validation loss as the default to preserve existing behaviour, while allowing an explicit selection metric such as val_roc_auc or val_f1. Never tune on test data.
8. Add class counts and split manifest hash to every run's metadata. Fail early on empty splits or missing class labels.
9. Fix the execution guide commands so they match real CLI options. Make documentation distinguish paper-reported metrics from results actually reproduced by this repository.
10. Add tests for deterministic split/manifests, leakage checks, isolated checkpoint directories, resume state restoration, metric computation, one-class validation, atomic checkpoint saving, and both Track A/Track B CLI parsing.

## Data / scientific integrity requirements
- Do not fabricate or copy the paper's reported accuracy/AUC into project results.
- Keep test sets untouched until model selection is complete.
- Report mean and standard deviation across seeds 42, 123, and 2025 for final experiments.
- Log exact dataset source, version, class counts, generator/manipulation breakdown, split manifest, software versions, device, and git commit.
- Use AMP only when CUDA is available. Keep CPU smoke tests small.
- For FaceForensics++, enforce source-video-disjoint train/val/test splits if metadata can establish video provenance. If provenance is unavailable for the current folders, document that limitation and do not call the split leakage-free.
- Do not train Track A on synthetic toy samples and report it as benchmark performance.
- Do not download datasets automatically without checking license, size, disk space, and explicit approval.

## Validation
- Run focused tests, then the full pytest suite.
- Run CPU smoke test only on a tiny synthetic batch created inside tests, not as a benchmark.
- Do not start long training until a CUDA device and required datasets are verified.
- Update RESOURCE_READINESS.md and PHASE_STATUS.md with exact evidence.