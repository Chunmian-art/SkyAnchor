import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _skyfind_summary_literal():
    source = (REPO_ROOT / "eval" / "eval_skyfind.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    for node in ast.walk(module):
        if (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "summary"
                        for target in node.targets)
                and isinstance(node.value, ast.Dict)):
            return {
                key.value: value
                for key, value in zip(node.value.keys, node.value.values)
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            }
    raise AssertionError("SkyFind summary dictionary not found")


def test_skyfind_summary_discloses_unsigned_artifacts_and_trust_scope():
    summary = _skyfind_summary_literal()

    assert ast.literal_eval(summary["prediction_artifacts_signed"]) is False
    reproducibility = ast.literal_eval(summary["reproducibility_scope"])
    authenticity = ast.literal_eval(summary["authenticity_scope"])
    assert "primary-process metric recomputation" in reproducibility
    assert "not attested" in reproducibility
    assert "unsigned" in authenticity
    assert "do not prove" in authenticity


def test_evaluation_docs_scope_effective_provenance_to_protocolized_tools():
    documentation = (REPO_ROOT / "docs" / "EVALUATION.md").read_text(encoding="utf-8")

    assert "The protocolized model-loading evaluators" in documentation
    assert "Every model-loading evaluator" not in documentation
    assert "legacy `skyanchor.eval.infer_general`" in documentation
    assert "explicitly unverified legacy path" in documentation
