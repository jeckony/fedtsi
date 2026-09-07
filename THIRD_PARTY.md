# Third-party attribution

The federated-learning framework and dataset utilities build on
[PFLlib](https://github.com/TsingZ0/PFLlib). Its
[upstream Apache-2.0 license](https://github.com/TsingZ0/PFLlib/blob/master/LICENSE)
is retained in [third_party/PFLlib-LICENSE](third_party/PFLlib-LICENSE).

The shared-protocol baseline adapters in `fedtsi/baselines/prototype.py` refer
to these authors' methods and public implementations:

| Method | Reference implementation | Upstream license |
|---|---|---|
| FedTGP | [TsingZ0/FedTGP](https://github.com/TsingZ0/FedTGP) | [Apache-2.0 copy](third_party/FedTGP-LICENSE) |
| TinyProto | [regulationLee/TinyProto](https://github.com/regulationLee/TinyProto) | [Apache-2.0 copy](third_party/TinyProto-LICENSE) |
| FedTopo | [Zhaoyang-Ma/FedTopo](https://github.com/Zhaoyang-Ma/FedTopo) | The upstream README declares Apache-2.0; its linked root LICENSE was unavailable when this notice was prepared |

These are adaptations for the common FedTSI data/model/evaluation protocol;
they are not unmodified snapshots of the reference repositories. Changes in
this repository include the FedTSI method, shared model interfaces, validation
and result accounting, YAML configuration and execution management, and
baseline integration. Original notices in source files are retained.

The copies in `third_party/` apply to the corresponding upstream material.
No blanket license for the authors' original contributions is asserted here.
Dependencies and datasets retain their own licenses and terms; their contents
are not included in this source release.
