# Archive verification receipt

The [demonstration ZIP](Pump-Watch-AI-demo.zip) contains 91 project files plus an internal SHA-256 manifest. The [external checksum](Pump-Watch-AI-demo.zip.sha256) covers the entire 9,584,019-byte archive.

```text
349a14ee5693467c107622ba69bd894bf1f8db45589963a5c7e59b525a00b732
```

The packaging check resolved 68 local Markdown and notebook references. The allowlist contained no duplicates or missing files. The common credential scan reported no matches. The writer verified ZIP integrity and compared each member with the workspace digest.

An independent extraction into a temporary directory reproduced every manifest digest. A Python process in isolated mode imported the extracted project and verified its model directory was inside that copy. Using the existing environment, FastAPI TestClient returned HTTP 200 and matched the approved synthetic example JSON on health, model-info, predict, reliability and explain. The temporary extraction was released after verification. The frontend startup check used the original workspace. No clean-machine installation was attempted.

The final workspace comparison matched 93 protected file hashes plus unchanged size and modification time for historical Notebook 04. See the [submission checks](../reports/submission_readiness.md) for scope and the [private use instructions](README.md) before sharing.

This receipt sits outside the ZIP because it records the digest of the completed archive.
