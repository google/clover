# How to contribute

We'd love to accept your patches and contributions to this project.

## Before you begin

### Sign our Contributor License Agreement

Contributions to this project must be accompanied by a
[Contributor License Agreement](https://cla.developers.google.com/about) (CLA).
You (or your employer) retain the copyright to your contribution; this simply
gives us permission to use and redistribute your contributions as part of the
project.

If you or your current employer have already signed the Google CLA (even if it
was for a different project), you probably don't need to do it again.

Visit <https://cla.developers.google.com/> to see your current agreements or to
sign a new one.

### Review our community guidelines

This project follows
[Google's Open Source Community Guidelines](https://opensource.google/conduct/).

## Contribution process

### Code reviews

All submissions, including submissions by project members, require review. We
use GitHub pull requests for this purpose. Consult
[GitHub Help](https://docs.github.com/en/pull-requests) for more
information on using pull requests.

### Building and testing

Use Bazelisk (which picks up `.bazelversion`), Python 3.12, and a C++17
toolchain to build and run the suite locally:

```bash
bazel build //...
bazel test --test_tag_filters=-requires-network //...
```

(`//:requirements.test` requires network access to check the Python lockfile;
omit `--test_tag_filters=-requires-network` if you want to run it as well.)
Uncached first builds compile LLVM/MLIR from source.

### Pull request import

Accepted pull requests are imported into Google's internal repository and
synchronized back to [github.com/google/clover](https://github.com/google/clover)
through [Copybara](https://github.com/google/copybara) once CLA and review checks
pass.
