// Fork image build. Fork-only file. Run from the repo root after fork/apply.sh
// has patched upstream/ and the tree has been staged into build/:
//
//   docker buildx bake -f fork/docker-bake.hcl cpu        (or gpu, or both)
//
// base-* build upstream's docker/Dockerfile unchanged; cpu/gpu add fork/Dockerfile.

variable "UPSTREAM_VERSION" { default = "unknown" }
variable "PATCH_REV"        { default = "parakeet" }
variable "RELEASE_TAG"      { default = "dev" }
variable "APT_REFRESH"      { default = "0" }

// Image name prefix and tag suffix for pushes; empty IMAGE = no tags (local test builds set tags with --set).
variable "IMAGE" { default = "" }
variable "SHA7"  { default = "dev" }

// The FROM line of upstream's docker/Dockerfile. tests/test_fork_layer.py
// fails when upstream changes it, so the cpu swap never silently stops working.
variable "CUDA_BASE" { default = "nvidia/cuda:12.9.1-cudnn-runtime-ubuntu22.04" }

group "default" { targets = ["cpu", "gpu"] }

target "_base" {
  context    = "build"
  dockerfile = "../docker/Dockerfile"
  platforms  = ["linux/amd64"]
  args = {
    UPSTREAM_VERSION = UPSTREAM_VERSION
    PATCH_REV        = PATCH_REV
    RELEASE_TAG      = RELEASE_TAG
    APT_REFRESH      = APT_REFRESH
  }
}

target "base-gpu" { inherits = ["_base"] }

target "base-cpu" {
  inherits = ["_base"]
  contexts = { (CUDA_BASE) = "docker-image://ubuntu:22.04" }
}

target "_fork" {
  context    = "build"
  dockerfile = "../fork/Dockerfile"
  platforms  = ["linux/amd64"]
}

target "cpu" {
  inherits = ["_fork"]
  contexts = { subgen-base = "target:base-cpu", fork = "fork" }
  args     = { VARIANT = "cpu" }
  tags     = IMAGE == "" ? [] : ["${IMAGE}:latest", "${IMAGE}:cpu-${SHA7}"]
}

target "gpu" {
  inherits = ["_fork"]
  contexts = { subgen-base = "target:base-gpu", fork = "fork" }
  args     = { VARIANT = "gpu" }
  tags     = IMAGE == "" ? [] : ["${IMAGE}:gpu", "${IMAGE}:gpu-${SHA7}"]
}
