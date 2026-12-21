# Serverless Face Detection on AWS Lambda

An AWS SAM project that automatically detects faces in images uploaded to an S3
bucket, draws a green bounding box around each face using OpenCV's YuNet DNN
detector, and saves the annotated image to a **second** S3 bucket.

```
                1. Upload image
   ┌──────────┐  (ObjectCreated:*)   ┌──────────────────────────┐
   │  Source  │ ───────────────────▶ │  Lambda: FaceBoxFunction │
   │ S3 bucket│                      │  Python 3.12 + OpenCV    │
   └──────────┘                      │  layer + YuNet DNN model │
                                     └────────────┬─────────────┘
                                                  │ 2. get original + detect faces
                                                  │ 3. put annotated image
                                                  ▼
                                     ┌──────────────────────────┐
                                     │  Destination S3 bucket   │
                                     │  processed/<original key>│
                                     └──────────────────────────┘
```

![Annotated output produced by the deployed stack](docs/astronaut_annotated_aws.jpg)

*Output of the deployed stack for `tests/fixtures/astronaut.jpg` — the face is detected by YuNet and boxed in green.*

## What is included

| Path | Purpose |
| --- | --- |
| `template.yaml` | AWS SAM template: two S3 buckets, the Lambda layer, the function, S3 trigger, least-privilege IAM policy (or an existing role via `LambdaRoleArn`) and outputs. |
| `src/handler.py` | Lambda handler: reads the S3 event, downloads and decodes the image, detects faces, draws boxes and uploads the result. |
| `src/models/face_detection_yunet_2023mar.onnx` | YuNet DNN face detection model (232 KB, MIT license) bundled with the function code. See `src/models/LICENSE`. |
| `layers/requirements.txt` | Pinned dependencies packaged in the layer (`opencv-python-headless==4.10.0.84`, `numpy==1.26.4`). |
| `scripts/build_layer.py` | Builds `layers/opencv-layer.zip` for Lambda Python 3.12 / x86_64 without Docker. |
| `layers/opencv-layer.zip` | Prebuilt layer (about 65 MiB zipped, 196 MiB unzipped), built locally with `scripts/build_layer.py`. It is not committed to Git because of its size — run the build script once before deploying. |
| `tests/` | Unit tests using an in-memory S3 fake, plus checks on the built layer artifact. |
| `docs/astronaut_annotated_aws.jpg` | Actual output downloaded from the destination bucket after a test upload to the deployed stack. |
| `requirements-dev.txt` | Dependencies for running the tests locally. |

## How it works

1. `template.yaml` creates `SourceBucket` and `DestinationBucket` and subscribes
   the Lambda function to `s3:ObjectCreated:*` events on `SourceBucket`.
2. When an object is uploaded, the handler reads each S3 record, URL-decodes the
   key (handles spaces, `+`, and nested folders), and checks the file extension.
   Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`.
   Non-image objects are skipped and reported in the response.
3. The image is decoded with OpenCV and passed to YuNet, OpenCV's DNN face
   detector (`cv2.FaceDetectorYN`), loaded from the ONNX model bundled with the
   function. Only faces scoring at least `FACE_SCORE_THRESHOLD` (0.7 by default)
   survive non-maximum suppression, which keeps false positives on busy or plain
   backgrounds very low.
4. For every detected face, a green rectangle and a `Face N` label are drawn.
   The image is re-encoded in its original format and stored in the destination
   bucket as `<OUTPUT_PREFIX><original key>` (default prefix: `processed/`).
5. If no face is detected, the original bytes are copied unchanged to the
   destination bucket, so every valid image produces an output object.
6. The function returns a summary containing each output key, the number of
   faces detected, and the bounding box coordinates `(x, y, width, height)`.
   These details are also written to CloudWatch Logs.

## Prerequisites

- An AWS account and credentials configured for the AWS CLI/SAM CLI (for
  example with `aws configure` or AWS IAM Identity Center).
- [AWS SAM CLI](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html).
- AWS CLI (optional, for uploading/downloading test images).
- Python 3.9+ on your machine (only needed to rebuild the layer or run tests;
  Docker is **not** required). On Windows, if `python` is not on your PATH, use
  `py` instead of `python`.
- Network access to PyPI once to build the Lambda layer (`scripts/build_layer.py`).

## Deploy

Run these commands from the project root.

```bash
# 1. Build the Lambda layer (downloads Linux x86_64 wheels from PyPI; ~65 MiB zip).
python scripts/build_layer.py

# 2. Validate and build the application.
sam validate --lint
sam build

# 3. Deploy interactively (the first time).
sam deploy --guided
```

Suggested answers for `sam deploy --guided`:

| Prompt | Suggested value |
| --- | --- |
| Stack Name | `facebox-demo` |
| AWS Region | Your region, e.g. `us-east-1` |
| Parameter `BucketNamePrefix` | `facebox` or something unique to you, lowercase (3-22 chars: letters, digits, hyphens) |
| Parameter `OutputPrefix` | `processed/` (press Enter for the default) |
| Parameter `LambdaRoleArn` | Leave blank on a normal AWS account. In AWS Academy Learner Lab, enter `arn:aws:iam::<ACCOUNT_ID>:role/LabRole` (see below). |
| Confirm changes before deploy | `Y` |
| Allow SAM CLI IAM role creation | `Y` (only needed when `LambdaRoleArn` is blank) |
| `FaceBoxFunction` may not have authorization defined, Is this okay? | `Y` (only shown if prompted; S3 triggers do not add an API) |
| Save arguments to configuration file | `Y` |

The stack creates two buckets named:

- `<BucketNamePrefix>-source-<AWS account ID>-<AWS region>`
- `<BucketNamePrefix>-processed-<AWS account ID>-<AWS region>`

For example: `facebox-source-123456789012-us-east-1`. The account ID and region
keep the names globally unique. If you deploy a second copy of the stack in the
same account and region, pass a different `BucketNamePrefix`.

The first guided deployment creates `samconfig.toml` with your answers. After
that, later deployments only need:

```bash
sam build && sam deploy
```

### Deploying in AWS Academy Learner Lab

AWS Academy Learner Lab blocks `iam:CreateRole`, so the stack cannot create the
dedicated execution role there. Pass the lab's existing `LabRole` ARN through
the `LambdaRoleArn` parameter instead: the template then skips its own role
resources and uses `LabRole` as the function's execution role.

Load the lab credentials into your shell (in the lab, **AWS Details → Show**
next to **AWS CLI**, then copy the export commands) and deploy without prompts:

```bash
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)

sam build
sam deploy \
  --stack-name facebox-demo \
  --region us-east-1 \
  --resolve-s3 \
  --capabilities CAPABILITY_IAM CAPABILITY_AUTO_EXPAND \
  --parameter-overrides \
      BucketNamePrefix=facebox \
      LambdaRoleArn=arn:aws:iam::${ACCOUNT_ID}:role/LabRole \
  --no-confirm-changeset
```

- Use the region of your lab session (AWS Academy labs typically use
  `us-east-1`); the lab's permissions are tied to that region.
- `--resolve-s3` lets SAM CLI create a managed S3 bucket for deployment
  artifacts, which is needed because the OpenCV layer zip is larger than 50 MB.
- On Windows PowerShell, get the account ID with
  `$ACCOUNT_ID = (aws sts get-caller-identity --query Account --output text)` and
  pass `"LambdaRoleArn=arn:aws:iam::${ACCOUNT_ID}:role/LabRole"` as the override.
- Lab credentials and lab resources are temporary; redeploy if the lab session
  has expired.

### Get the bucket names from stack outputs

```bash
aws cloudformation describe-stacks \
  --stack-name facebox-demo \
  --query "Stacks[0].Outputs[?OutputKey=='SourceBucketName' || OutputKey=='DestinationBucketName'].[OutputKey,OutputValue]" \
  --output table
```

## Test it in AWS

1. Upload a test image (a public-domain NASA portrait is included in
   `tests/fixtures/astronaut.jpg`):

   ```bash
   aws s3 cp tests/fixtures/astronaut.jpg \
     s3://facebox-source-<ACCOUNT_ID>-<REGION>/samples/astronaut.jpg
   ```

2. Wait a few seconds, then list and download the result:

   ```bash
   aws s3 ls s3://facebox-processed-<ACCOUNT_ID>-<REGION>/processed/ --recursive
   aws s3 cp s3://facebox-processed-<ACCOUNT_ID>-<REGION>/processed/samples/astronaut.jpg ./astronaut_annotated.jpg
   ```

   Open `astronaut_annotated.jpg` to see the green box around the face.

3. Follow the function logs while uploading:

   ```bash
   sam logs -n FaceBoxFunction --stack-name facebox-demo --tail
   ```

   The log line shows both S3 paths and the number of faces detected.

4. Try other cases: upload an image with several faces, an image with no face
   (it is copied unchanged), a `.png` or `.webp` file, and a `.txt` file (the
   invocation is skipped).

> **Bucket names must be unique.** If the prefix you choose causes a
> `BucketAlreadyExists` or `BucketAlreadyOwnedByYou` error, redeploy with a
> different `BucketNamePrefix`.

## Configuration

### Template parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `BucketNamePrefix` | `facebox` | Prefix for both bucket names. Use 3-22 lowercase letters, digits, or hyphens, and pick a different prefix for each stack in the same account and region. |
| `OutputPrefix` | `processed/` | Prefix added to output keys in the destination bucket. |
| `LambdaRoleArn` | _(empty)_ | Optional ARN of an existing execution role for the Lambda function. When empty, the stack creates a dedicated least-privilege role. In AWS Academy Learner Lab, set it to `arn:aws:iam::<ACCOUNT_ID>:role/LabRole`. |

### Environment variables

These environment variables are set in `template.yaml` and read by the handler:

| Variable | Default | Description |
| --- | --- | --- |
| `OUTPUT_BUCKET` | destination bucket | Bucket that receives the annotated images. Must differ from the source bucket. |
| `OUTPUT_PREFIX` | `processed/` | Prefix added to output keys. Set it to an empty string to keep the original key. |
| `FACE_MODEL_NAME` | `face_detection_yunet_2023mar.onnx` | YuNet ONNX model loaded from the `models/` folder bundled with the function code. |
| `FACE_MODEL_PATH` | _(empty)_ | Optional absolute path to a custom YuNet ONNX model; overrides `FACE_MODEL_NAME` when set. |
| `FACE_SCORE_THRESHOLD` | `0.7` | Minimum detection confidence in `(0, 1]`. Raise it (e.g. `0.8`) for fewer false positives, or lower it (e.g. `0.6`) to catch harder faces. |
| `FACE_NMS_THRESHOLD` | `0.3` | Non-maximum suppression IoU threshold in `(0, 1]`; lower values remove overlapping boxes more aggressively. |
| `FACE_TOP_K` | `5000` | Maximum number of raw detections kept before NMS (integer >= 1). |

Function settings in the template: Python 3.12, x86_64, 512 MB memory, 60 second
timeout, 512 MB is enough for typical photos; increase `MemorySize` if you plan
to process very large images.

## Lambda layer

- OpenCV cannot be installed as plain Python code on Lambda because it ships
  native Linux libraries. It is therefore packaged as a layer containing
  `opencv-python-headless==4.10.0.84` and `numpy==1.26.4` wheels built for
  `manylinux2014_x86_64` / CPython 3.12.
- Layer layout:

  ```
  python/lib/python3.12/site-packages/
    cv2/                             # OpenCV Python package (includes cv2.FaceDetectorYN) + data files
    numpy/                           # NumPy
    numpy.libs/                      # NumPy native libraries (OpenBLAS, etc.)
    opencv_python_headless.libs/     # OpenCV native libraries
  ```

  Lambda adds `/opt/python/lib/python3.12/site-packages` to `PYTHONPATH`
  automatically, so `import cv2` and `import numpy` resolve from the layer.
  OpenCV 4.10's main package already contains `cv2.FaceDetectorYN`, so the layer
  did not need any change for the detector. The small YuNet ONNX model lives in
  `src/models/` and is deployed inside the function package.
- `scripts/build_layer.py` calls `pip install` with explicit `--platform`,
  `--python-version`, and `--abi` flags, so it downloads Linux x86_64 wheels
  even when run on Windows or macOS. It removes caches and checks that the
  uncompressed size stays under Lambda's 250 MB limit.
- The layer zip is about 65 MiB, which is above the 50 MiB limit for
  `aws lambda publish-layer-version --zip-file`. Deploy with `sam deploy`
  (which uploads artifacts through S3) instead of publishing the layer manually.
- `opencv-python-headless` is used instead of `opencv-python` because Lambda
  has no GUI libraries (`libGL`, etc.).

## Local tests

The unit tests do not call AWS. They inject an in-memory fake S3 client and use
the images in `tests/fixtures/`.

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

The tests cover:

- Uploading a face image: detection, green box drawing, format/ContentType,
  destination key and return value.
- Multiple faces in one image.
- An image with no face: original bytes are copied unchanged.
- URL-encoded keys with spaces and `+`.
- Uppercase file extensions and prefixes without a trailing slash.
- Skipping non-image uploads and ignoring delete/non-S3 events.
- Corrupt/empty objects, missing `OUTPUT_BUCKET`, same source/destination bucket,
  and invalid face-detection settings.
- YuNet model resolution, box clamping/sorting at image edges, filtering by
  `FACE_SCORE_THRESHOLD`, missing model file, and noise/tiny images.
- Layer zip structure, OpenCV package data, Linux-only shared libraries, and
  the 250 MB uncompressed limit.

## Design notes

- **Detector: YuNet instead of a Haar cascade.** Haar cascades are fast but
  produce false positives on busy or even plain backgrounds and miss angled
  faces. YuNet (`cv2.FaceDetectorYN`, built into the OpenCV 4.10 layer) is a
  small (~232 KB) DNN model with much better precision and recall. It is
  bundled with the function code, so the layer is unchanged.

- **No circular dependency in CloudFormation.** The function's IAM policy builds
  the bucket ARNs from the same stack parameters, account ID, and region as the
  bucket names instead of using `!Ref SourceBucket`. Referencing the trigger
  bucket directly would create the cycle
  `SourceBucket -> Lambda permission -> Function -> Role -> SourceBucket`.
- **No recursion.** The source and destination buckets are separate, and the
  handler also rejects an invocation where the source bucket equals
  `OUTPUT_BUCKET`.
- **Least privilege.** On a normal AWS account, the stack creates a dedicated
  role that can only `s3:GetObject` from the source bucket and `s3:PutObject` to
  the destination bucket, plus the CloudWatch Logs permissions needed by Lambda.
  In AWS Academy Learner Lab (where `iam:CreateRole` is blocked), set
  `LambdaRoleArn` to the existing `LabRole`; the conditional role resources are
  then not created.
- **Encryption and public access.** Both buckets use SSE-S3 encryption and
  block all public access.
- **Idempotency.** Output keys are deterministic (`processed/<source key>`), so
  an S3 at-least-once delivery simply overwrites the same result.

## Limitations and possible extensions

- YuNet handles a wide range of poses, but extremely small, blurry, heavily
  occluded, or cut-off faces can still be missed. Lower
  `FACE_SCORE_THRESHOLD` (e.g. `0.6`) to catch more faces, or raise it
  (e.g. `0.8`) if a false positive appears on a busy image.
- This project detects faces only; it does not identify people.
- EXIF metadata (camera details, thumbnails) is not preserved when an annotated
  image is re-encoded; EXIF orientation is applied when decoding with OpenCV 4.x.
- To customize the S3 event filter, edit the `ImageUploaded` event in
  `template.yaml`.

## Clean up

Empty both buckets first (CloudFormation cannot delete non-empty buckets), then
delete the stack:

```bash
aws s3 rm s3://facebox-source-<ACCOUNT_ID>-<REGION> --recursive
aws s3 rm s3://facebox-processed-<ACCOUNT_ID>-<REGION> --recursive
sam delete --stack-name facebox-demo
```

## Credits

`tests/fixtures/astronaut.jpg` is a public-domain NASA image of astronaut Eileen
Collins, converted from the sample image formerly distributed with
scikit-image. See `tests/fixtures/README.md`.

The face detector is YuNet (`face_detection_yunet_2023mar.onnx`) from
[OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet),
MIT License, Copyright (c) 2020 Shiqi Yu. The license text is in
`src/models/LICENSE`.
