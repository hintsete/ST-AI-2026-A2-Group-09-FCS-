"""Wheel-metadata, offline-bootstrap and notebook tests. No genuine models."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from fcs.revision import final_design as d
from fcs.revision.offline_release import make_notebook, finish, payload_hashes
from fcs.revision.offline_wheels import ROOTS,inspect,write_manifest


def runtime_module():
    s=importlib.util.spec_from_file_location("offline_runtime",Path("scripts/kaggle_offline_runtime.py"))
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def fake_wheel(root,name,version,requires=(),python=">=3.9",tag="py3-none-any"):
    root.mkdir(parents=True,exist_ok=True)
    distribution=name.replace("-","_")
    p=root/f"{distribution}-{version}-{tag}.whl"
    with zipfile.ZipFile(p,"w") as z:
        prefix=f"{distribution}-{version}.dist-info"
        z.writestr(prefix+"/METADATA",f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\nRequires-Python: {python}\nLicense: BSD-3-Clause\n"+"".join(f"Requires-Dist: {r}\n" for r in requires)+"\n")
        z.writestr(prefix+"/LICENSE","synthetic licence fixture, not a software licence grant")
    return p


def root_wheels(root):
    for name,version in ROOTS.items():
        fake_wheel(root,name,version,requires=["extra_dep>=1;python_version>='3.12'","unneeded;python_version<'3.12'"] if name=="torch" else [])


def test_target_marker_closure_rejects_missing_and_wrong_versions(tmp_path):
    root_wheels(tmp_path)
    with pytest.raises(ValueError,match="Unsatisfied transitive"):inspect(tmp_path)
    extra=fake_wheel(tmp_path,"extra_dep","1.1")
    records,edges=inspect(tmp_path)
    assert records["torch"]["version"]=="2.6.0+cu124"
    assert any(e["package"]=="torch" for e in edges)
    assert not any("unneeded" in e["requires"] for e in edges)


def test_license_hash_lock_manifest_and_cp312_compatibility(tmp_path):
    wheels=tmp_path/"wheels";root_wheels(wheels);fake_wheel(wheels,"extra_dep","1.1")
    destination=tmp_path/"package";destination.mkdir()
    m=write_manifest(wheels,destination)
    assert len(m["packages"])==10 and len(m["dependency_edges"])==1
    assert "--hash=sha256:" in (destination/"requirements-offline.lock").read_text()
    assert len(list((destination/"licenses").rglob("METADATA.txt")))==10
    assert len(list((destination/"licenses").rglob("LICENSE")))==10
    assert m["lock_sha256"]==d.sha(destination/"requirements-offline.lock")


def test_vendored_metadata_is_not_a_second_top_level_distribution(tmp_path):
    root_wheels(tmp_path);fake_wheel(tmp_path,"extra_dep","1.1")
    p=next(tmp_path.glob("setuptools-*.whl"))
    with zipfile.ZipFile(p,"a") as z:z.writestr("setuptools/_vendor/vendor-1.dist-info/METADATA","Name: vendor\nVersion: 1\n")
    records,_=inspect(tmp_path)
    assert records["setuptools"]["version"]=="75.6.0" and "vendor" not in records


def test_non_ascii_license_metadata_is_serializable(tmp_path):
    wheels=tmp_path/"wheels";root_wheels(wheels);fake_wheel(wheels,"extra_dep","1.1")
    # email represents raw UTF-8 headers as Header objects under compat32 policy.
    p=fake_wheel(wheels,"unicode_notice","1.0")
    with zipfile.ZipFile(p,"w") as z:
        z.writestr("unicode_notice-1.0.dist-info/METADATA","Metadata-Version: 2.1\nName: unicode-notice\nVersion: 1.0\nLicense: Copyright © contributors\n\n".encode())
    destination=tmp_path/"package";destination.mkdir()
    m=write_manifest(wheels,destination)
    assert isinstance(next(p for p in m["packages"] if p["canonical_name"]=="unicode-notice")["license_field"],str)


@pytest.mark.parametrize("tag,python",[("cp313-cp313-linux_x86_64",">=3.9"),("py3-none-any",">=3.13")])
def test_incompatible_wheels_fail(tmp_path,tag,python):
    fake_wheel(tmp_path,"bad","1.0",tag=tag,python=python)
    with pytest.raises(ValueError):inspect(tmp_path)


def small_runtime_bundle(root):
    (root/"wheels").mkdir(parents=True)
    p=fake_wheel(root/"wheels","pip","25.3")
    (root/"requirements-offline.lock").write_text(f"pip==25.3 --hash=sha256:{d.sha(p)}\n")
    m=dict(identity="synthetic",packages=[dict(canonical_name="pip",version="25.3",filename=p.name,sha256=d.sha(p))],lock_sha256=d.sha(root/"requirements-offline.lock"))
    d.write(root/"OFFLINE_DEPENDENCIES.json",m)
    return m


def test_offline_install_uses_existing_python_no_index_and_is_idempotent(tmp_path):
    bundle=tmp_path/"bundle";small_runtime_bundle(bundle);root=tmp_path/"environment"
    module=runtime_module();calls=[]
    report=dict(packages={"torch":"2.6.0+cu124"},cuda="12.4",cuda_available=True,gpu="Tesla T4",compiled_arches="sm_50 sm_75 sm_90")
    def call(args,**kw):
        calls.append((args,kw))
        if "venv" in args:
            p=Path(args[-1])/"bin/python";p.parent.mkdir(parents=True);p.touch()
        if any("sys.version_info" in str(a) for a in args):out="[3,12,3]"
        elif "list" in args:out='[{"name":"pip","version":"25.3"}]'
        elif any("compiled_arches" in str(a) for a in args):out=json.dumps(report)
        else:out=""
        return SimpleNamespace(stdout=out)
    python=module.setup(bundle,root,call=call)
    module.setup(bundle,root,call=call)
    assert sum("venv" in a for a,_ in calls)==1
    assert all(kw["env"]["PIP_NO_INDEX"]=="1" for _,kw in calls)
    installs=[a for a,_ in calls if "install" in a]
    assert len(installs)==2 and all("--no-index" in a and "--require-hashes" in a and "--no-deps" in a for a in installs)
    assert all(a[0] in ("/usr/bin/python3.12",str(python)) for a,_ in calls)
    assert not any("download"==x or "uv"==x or "http" in x for a,_ in calls for x in a)


def test_missing_or_changed_wheel_fails_before_subprocess(tmp_path):
    bundle=tmp_path/"bundle";m=small_runtime_bundle(bundle)
    wheel=bundle/"wheels"/m["packages"][0]["filename"]
    wheel.write_text("corrupt")
    def fail(*a,**kw):raise AssertionError("no subprocess before checksum pass")
    with pytest.raises(RuntimeError,match="checksum"):runtime_module().setup(bundle,tmp_path/"env",call=fail)
    wheel.rename(bundle/"elsewhere.whl")
    with pytest.raises(RuntimeError,match="Missing/unlisted"):runtime_module().verify_wheels(bundle)


def test_offline_notebook_disabled_absolute_interpreter_and_no_network_setup():
    n=make_notebook("expected-offline-identity");code=[c for c in n["cells"] if c["cell_type"]=="code"]
    assert len(code)==5
    text="\n".join("".join(c["source"]) for c in n["cells"])
    assert "START_MAIN = False" in text and "expected-offline-identity" in text
    assert "kaggle_offline_runtime.py" in text and "str(PYTHON)" in text
    assert "SHARD_INDEX" not in text and "uv python" not in text and "pip install" not in text
    for c in code:
        compile("".join(c["source"]),"<offline-notebook>","exec")
        assert not c["outputs"] and c["execution_count"] is None


def test_finish_refuses_unverified_environment(tmp_path):
    report=tmp_path/"unverified.json";d.write(report,{"offline_install_and_imports_passed":False})
    with pytest.raises(ValueError,match="unverified/incomplete"):finish(tmp_path/"missing",report,{})


def test_payload_excludes_generated_cross_python_bytecode(tmp_path):
    (tmp_path/"source.py").write_text("# source\n")
    (tmp_path/"__pycache__").mkdir();(tmp_path/"__pycache__/source.cpython-310.pyc").write_bytes(b"cache")
    assert set(payload_hashes(tmp_path))=={"source.py"}
