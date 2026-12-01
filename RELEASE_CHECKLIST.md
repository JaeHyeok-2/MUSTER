# Release checklist

- [x] M=3, H=4, K=8 configuration is explicit and tested.
- [x] Core source hash matches the final execution protocol.
- [x] Query-unit extraction matches all 2,190 recorded questions.
- [x] Checkpoints, datasets, page images, caches, and raw results are excluded.
- [x] User-PDF retrieval entry point is included.
- [x] Dockerfile and GHCR publication workflow are included.
- [x] Dataset non-redistribution limitation is stated in the README.
- [ ] Build the Docker image on a Docker/NVIDIA host.
- [ ] Run one real-PDF container smoke test.
- [ ] Select the lab GitHub organization/repository.
- [ ] Enable GitHub Packages for the selected repository.
- [ ] Add the final citation after author/title metadata can be disclosed.
