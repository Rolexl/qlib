from examples.cross_sectional_rank_audit_v1.verify_audit_manifest import verify


def test_audit_manifest_identity_and_hashes() -> None:
    result = verify()
    assert result["decision"] == "PASS_AUDIT_MANIFEST_IDENTITY_AND_SHA256"
    assert result["files_verified"] == 29
    assert result["unread_cutoff"] == "2026-04-01"
