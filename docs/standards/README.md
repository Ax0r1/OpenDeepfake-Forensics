# Standards alignment (mapping, not certification)

No ISO/NIST/C2PA certification or formal conformance is claimed.

| Framework | Relevant requirement | Project component | Verification |
|---|---|---|---|
| NIST AI RMF 1.0 GOVERN/MAP | documented limitations, intended use | README honest limits, MODEL_CARD.md | doc review |
| NIST AI RMF MEASURE | calibration, uncertainty, abstention | fusion calibration (Platt/temperature/isotonic), INCONCLUSIVE policy | tests/test_competition_upgrade.py |
| NIST AI RMF MANAGE | monitoring, incident limits | /api/v1/system/status, SECURITY.md | API tests |
| NIST SP 800-218 SSDF | secure build, vuln management | CI ruff+bandit blocking, SBOM | CI workflow |
| ISO/IEC 42001:2023 | AI lifecycle governance concepts | model registry, dataset cards, changelog | doc review |
| C2PA | provenance interpretation | provenance module (marker detection only; full crypto validation needs c2pa-python + trust list) | provenance tests |
| OWASP API Security | authn/authz, rate limiting, bounded uploads | FastAPI single implementation, owner-scoped jobs/reports | API auth tests |
| WCAG 2.2 | dashboard accessibility principles | Streamlit defaults; not independently audited | not verified |
