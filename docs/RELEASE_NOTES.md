# Public release notes

- The repository provides the Spec2Formula implementation, reference configuration,
  artificial example spectra and the native candidate enumerator source.
- The CLI reserves output before model loading and publishes completed results
  atomically without replacing existing targets. Incomplete runs retain partial output.
- The MassBank materials include the 18,583-spectrum Orbitrap and 22,573-spectrum
  common QTOF manifests, record-level attribution, archived ranks and metric tables.
  The reconstruction script verifies checksums against the pinned source release.
- Public CPU tests cover chemistry, input, output concurrency, inference protocol
  and MassBank processing. GitHub Actions runs these tests on pushes and pull requests.
- The project software and documentation use [CC BY-NC 4.0](../LICENSE).
  MassBank records retain their original terms. Licensing for the private weights
  and training-derived priors is pending.

The supplied MassBank ranks allow recomputation of the paper's archived external
evaluation tables. New inference requires an authorized compatible set of model assets.
