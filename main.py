
import copy
import io
import math
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from Bio.PDB import MMCIFParser, PDBParser, ShrakeRupley
from Bio.PDB.Polypeptide import is_aa
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


# ------------------------------------------------------------
# 1. 기본 설정
# ------------------------------------------------------------

st.set_page_config(
    page_title="Protein 3D Structure Explorer",
    page_icon="🧬",
    layout="wide"
)

UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/search"
AF_URL = "https://alphafold.ebi.ac.uk/api/prediction"

ORGANISMS = {
    "사람 (Homo sapiens)": "9606",
    "생쥐 (Mus musculus)": "10090",
    "랫트 (Rattus norvegicus)": "10116",
    "소 (Bos taurus)": "9913",
    "대장균 (Escherichia coli)": "562",
    "전체 생물종": None,
}

AA_MAP = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}

st.markdown("""
<style>
.main-title {
    font-size: 2.1rem;
    font-weight: 800;
}
.subtitle {
    color: #64748b;
    font-size: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# 2. UniProt API: 단백질 검색
# ------------------------------------------------------------

def _protein_name(entry):

    desc = entry.get("proteinDescription", {})

    name = (
        desc.get("recommendedName", {})
        .get("fullName", {})
        .get("value")
    )

    if not name:

        alternatives = desc.get("alternativeNames", [])

        if alternatives:

            name = alternatives[0].get(
                "fullName", {}
            ).get("value")

    return (
        name
        or entry.get("uniProtkbId")
        or entry.get("primaryAccession", "이름 미상")
    )


def _parse_uniprot(entry):

    genes = [
        g.get("geneName", {}).get("value", "")
        for g in entry.get("genes", [])
    ]

    genes = [g for g in genes if g]

    seq = entry.get("sequence", {})

    return {
        "accession": entry.get("primaryAccession", ""),
        "name": _protein_name(entry),
        "entry_name": entry.get("uniProtkbId", ""),
        "gene": ", ".join(genes) if genes else "정보 없음",
        "organism": entry.get(
            "organism", {}
        ).get("scientificName", "정보 없음"),
        "length": seq.get("length", 0),
        "sequence": seq.get("value", ""),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def search_uniprot(term, organism_id, limit=20):

    term = term.strip()

    if not term:
        return []

    accession_like = bool(
        re.fullmatch(
            r"[A-Z0-9]{6,10}(?:-[0-9]+)?",
            term.upper()
        )
    )

    if accession_like:

        queries = [
            f"accession:{term.upper()}"
        ]

    else:

        queries = [term]

        # 예: TNF-alpha 검색 결과가 없으면 TNF 유전자명도 검색
        if (
            re.fullmatch(r"[A-Za-z0-9_-]+", term)
            and "-" in term
        ):

            queries.append(
                f"gene:{term.split('-')[0]}"
            )

        queries.append(
            f'protein_name:"{term}"'
        )

    headers = {
        "Accept": "application/json",
        "User-Agent": "Protein3DStructureExplorer/1.0"
    }

    fields = (
        "accession,id,protein_name,gene_names,"
        "organism_name,length,sequence"
    )

    found = {}
    last_error = None

    for base_query in queries:

        query = f"({base_query})"

        if organism_id:

            query += f" AND organism_id:{organism_id}"

        params = {
            "query": query,
            "format": "json",
            "size": limit,
            "fields": fields
        }

        try:

            response = requests.get(
                UNIPROT_URL,
                params=params,
                headers=headers,
                timeout=30
            )

            response.raise_for_status()

            data = response.json().get(
                "results", []
            )

            for item in data:

                parsed = _parse_uniprot(item)

                if parsed["accession"]:

                    found[parsed["accession"]] = parsed

            if found:
                break

        except requests.RequestException as exc:

            last_error = exc

        except (ValueError, KeyError) as exc:

            last_error = exc

    if not found and last_error:

        raise RuntimeError(
            f"UniProt 검색 중 오류가 발생했습니다: {last_error}"
        )

    return list(found.values())


# ------------------------------------------------------------
# 3. AlphaFold Database API: 예측 모델 검색
# ------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def get_alphafold_models(accession):

    accession = accession.strip().upper()

    if not re.fullmatch(
        r"[A-Z0-9-]{6,12}",
        accession
    ):

        raise ValueError(
            "올바른 UniProt accession이 아닙니다."
        )

    response = requests.get(
        f"{AF_URL}/{accession}",
        timeout=30,
        headers={"Accept": "application/json"}
    )

    if response.status_code == 404:
        return []

    response.raise_for_status()

    payload = response.json()

    if isinstance(payload, dict):
        payload = [payload]

    models = []

    for rec in payload:

        if rec.get("entityType", "protein") != "protein":
            continue

        if rec.get("providerId") not in (None, "GDM"):
            continue

        models.append({

            "model_id": (
                rec.get("modelEntityId")
                or rec.get("entryId")
                or "모델 ID 미상"
            ),

            "accession": rec.get(
                "uniprotAccession",
                accession
            ),

            "sequence": (
                rec.get("sequence")
                or rec.get("uniprotSequence")
                or ""
            ),

            "start": rec.get(
                "sequenceStart",
                rec.get("uniprotStart", 1)
            ),

            "end": rec.get(
                "sequenceEnd",
                rec.get("uniprotEnd", 0)
            ),

            "version": rec.get("latestVersion"),

            "global_metric": rec.get("globalMetricValue"),

            "pdb_url": rec.get("pdbUrl"),

            "cif_url": rec.get("cifUrl"),

            "plddt_url": rec.get("plddtDocUrl"),

            "pae_url": rec.get("paeDocUrl"),

            "organism": rec.get(
                "organismScientificName", ""
            ),

        })

    models.sort(
        key=lambda m: m.get("version") or 0,
        reverse=True
    )

    return models


# ------------------------------------------------------------
# 4. 예측 구조 파일 다운로드
# ------------------------------------------------------------

@st.cache_data(ttl=86400, show_spinner=False)
def download_structure(pdb_url, cif_url):

    candidates = [
        (pdb_url, "pdb"),
        (cif_url, "cif")
    ]

    errors = []

    for url, fmt in candidates:

        if not url:
            continue

        try:

            response = requests.get(
                url,
                timeout=60
            )

            response.raise_for_status()

            if not response.text.strip():

                raise ValueError(
                    "빈 구조 파일입니다."
                )

            return response.text, fmt, url

        except Exception as exc:

            errors.append(str(exc))

    raise RuntimeError(
        "구조 파일 다운로드 실패: "
        + " / ".join(errors)
    )


# ------------------------------------------------------------
# 5. 구조 파일 읽기
# ------------------------------------------------------------

def parse_model(text, fmt):

    if fmt == "cif":

        parser = MMCIFParser(QUIET=True)

    else:

        parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        "alphafold",
        io.StringIO(text)
    )

    models = list(structure.get_models())

    if not models:

        raise ValueError(
            "구조 파일에 모델이 없습니다."
        )

    return models[0]


def protein_only_model(model):

    result = copy.deepcopy(model)

    for chain in list(result):

        for residue in list(chain):

            if not is_aa(
                residue,
                standard=False
            ):

                chain.detach_child(
                    residue.id
                )

                continue

            for atom in list(residue):

                if (
                    atom.element or ""
                ).strip().upper() in {"H", "D"}:

                    residue.detach_child(
                        atom.id
                    )

    return result


# ------------------------------------------------------------
# 6. 단백질 구조 수학적 분석
# ------------------------------------------------------------

def analyze_structure(
    text,
    fmt,
    surface_points=100,
    contact_cutoff=8.0
):

    model = protein_only_model(
        parse_model(text, fmt)
    )

    if not list(model.get_atoms()):

        raise ValueError(
            "분석할 단백질 원자가 없습니다."
        )

    # 잔기 수준의 SASA 계산
    ShrakeRupley(
        n_points=int(surface_points)
    ).compute(
        model,
        level="R"
    )

    rows = []

    coords = []
    labels = []
    chains = []
    residue_numbers = []
    plddts = []

    for chain in model:

        for residue in chain:

            if not is_aa(
                residue,
                standard=False
            ):
                continue

            aa = AA_MAP.get(
                residue.resname.upper(),
                "X"
            )

            number = residue.id[1]

            insertion = str(
                residue.id[2]
            ).strip()

            label = (
                f"{chain.id}:{aa}{number}{insertion}"
            )

            ca = (
                residue["CA"]
                if "CA" in residue
                else None
            )

            confidence = (
                float(ca.bfactor)
                if ca is not None
                else np.nan
            )

            rows.append({

                "순번": len(rows) + 1,

                "체인": chain.id,

                "잔기 번호": number,

                "아미노산": aa,

                "잔기": label,

                "SASA (Å²)": float(
                    getattr(residue, "sasa", 0.0)
                ),

                "pLDDT": confidence,

            })

            if ca is not None:

                coords.append(
                    ca.coord.astype(float)
                )

                labels.append(label)

                chains.append(chain.id)

                residue_numbers.append(number)

                plddts.append(confidence)

    residue_df = pd.DataFrame(rows)

    if residue_df.empty or not coords:

        raise ValueError(
            "Cα 원자 또는 아미노산 잔기를 찾지 못했습니다."
        )

    coords = np.asarray(
        coords,
        dtype=float
    )

    if len(coords) > 5000:

        raise ValueError(
            "이 단백질은 분석 잔기 수가 5,000개를 초과합니다. "
            "계산량을 줄이기 위해 더 짧은 단백질이나 특정 도메인을 선택해 주세요."
        )

    # 큰 단백질은 메모리를 고려하여 전체 거리 행렬을 저장하지 않음
    distance_matrix = (
        cdist(coords, coords)
        if len(coords) <= 1200
        else None
    )

    # KD-tree를 이용한 가까운 Cα 원자 쌍 검색
    pairs = cKDTree(coords).query_pairs(
        r=float(contact_cutoff),
        output_type="set"
    )

    contact_rows = []

    for i, j in pairs:

        # 같은 체인에서 서열상 이웃한 잔기는 제외
        if (
            chains[i] == chains[j]
            and abs(
                residue_numbers[i] - residue_numbers[j]
            ) <= 3
        ):
            continue

        pair_distance = float(
            np.linalg.norm(
                coords[i] - coords[j]
            )
        )

        contact_rows.append({

            "잔기 1": labels[i],

            "잔기 2": labels[j],

            "Cα 거리 (Å)": pair_distance,

        })

    contact_df = pd.DataFrame(
        contact_rows,
        columns=[
            "잔기 1",
            "잔기 2",
            "Cα 거리 (Å)"
        ]
    )

    if not contact_df.empty:

        contact_df = contact_df.sort_values(
            "Cα 거리 (Å)"
        ).reset_index(drop=True)

    # 누적 표면적
    residue_df["누적 SASA (Å²)"] = (
        residue_df["SASA (Å²)"].cumsum()
    )

    # 누적 표면적의 잔기별 변화량
    residue_df["누적 SASA 변화량/잔기"] = (
        residue_df["누적 SASA (Å²)"]
        .diff()
        .fillna(
            residue_df["누적 SASA (Å²)"]
        )
    )

    valid_plddt = residue_df["pLDDT"].dropna()

    return {

        "residue_df": residue_df,

        "contact_df": contact_df,

        "coords": coords,

        "labels": labels,

        "chains": chains,

        "plddts": plddts,

        "distance_matrix": distance_matrix,

        "total_sasa": float(
            residue_df["SASA (Å²)"].sum()
        ),

        "mean_plddt": (
            float(valid_plddt.mean())
            if len(valid_plddt)
            else None
        ),

        "n_ca": len(coords),

    }


# ------------------------------------------------------------
# 7. 3차원 구조 시각화
# ------------------------------------------------------------

def make_3d_plot(result):

    fig = go.Figure()

    coords = result["coords"]
    labels = result["labels"]
    chains = result["chains"]
    plddts = result["plddts"]

    unique_chains = list(
        dict.fromkeys(chains)
    )

    for chain_id in unique_chains:

        idx = [
            i for i, c in enumerate(chains)
            if c == chain_id
        ]

        xyz = coords[idx]

        confidence = [
            plddts[i] for i in idx
        ]

        names = [
            labels[i] for i in idx
        ]

        fig.add_trace(

            go.Scatter3d(

                x=xyz[:, 0],

                y=xyz[:, 1],

                z=xyz[:, 2],

                mode="lines+markers",

                name=f"Chain {chain_id}",

                text=names,

                customdata=confidence,

                hovertemplate=(
                    "%{text}<br>"
                    "pLDDT: %{customdata:.1f}"
                    "<extra></extra>"
                ),

                line={
                    "color": "#94A3B8",
                    "width": 4
                },

                marker={

                    "size": 3,

                    "color": confidence,

                    "colorscale": "RdYlGn",

                    "cmin": 0,

                    "cmax": 100,

                    "colorbar": (
                        {"title": "pLDDT"}
                        if chain_id == unique_chains[0]
                        else None
                    ),

                },

            )

        )

    fig.update_layout(

        title="AlphaFold 예측 구조 (Cα 원자 표시)",

        height=600,

        scene={

            "xaxis_title": "X (Å)",

            "yaxis_title": "Y (Å)",

            "zaxis_title": "Z (Å)",

            "aspectmode": "data",

        },

        margin={
            "l": 0,
            "r": 0,
            "b": 0,
            "t": 45
        },

    )

    return fig


def make_distance_heatmap(result, max_display=500):

    matrix = result["distance_matrix"]

    labels = result["labels"]

    step = max(
        1,
        math.ceil(len(labels) / max_display)
    )

    if matrix is None:

        sampled_coords = result["coords"][::step]

        sampled_matrix = cdist(
            sampled_coords,
            sampled_coords
        )

    else:

        sampled_matrix = matrix[
            ::step,
            ::step
        ]

    fig = px.imshow(

        sampled_matrix,

        x=labels[::step],

        y=labels[::step],

        aspect="auto",

        color_continuous_scale="Viridis_r",

        labels={

            "x": "아미노산 잔기",

            "y": "아미노산 잔기",

            "color": "Cα 거리 (Å)",

        },

        title="아미노산 Cα 원자 간 거리 행렬",

    )

    fig.update_layout(height=580)

    return fig, step


# ------------------------------------------------------------
# 8. 메인 화면
# ------------------------------------------------------------

st.markdown(
    '<div class="main-title">'
    '🧬 Protein 3D Structure Explorer'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    '단백질 이름 검색 · AI 예측 구조 조회 · 수학적 구조 분석'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "단백질 이름이나 UniProt ID를 검색하면 UniProt에서 정보를 가져오고, "
    "AlphaFold Database에 저장된 예측 3차원 구조를 불러옵니다."
)

st.info(
    "이 앱은 이미 AlphaFold Database에 등록된 예측 구조를 조회합니다. "
    "새로운 서열의 구조를 앱 안에서 처음부터 예측하는 기능은 아닙니다."
)


# ------------------------------------------------------------
# 9. 단백질 검색
# ------------------------------------------------------------

with st.form("protein_search_form"):

    c1, c2 = st.columns([3, 2])

    with c1:

        search_term = st.text_input(

            "단백질 이름 또는 UniProt ID",

            value="TNF-alpha",

            placeholder=(
                "예: TNF-alpha, insulin, hemoglobin, P01375"
            )

        )

    with c2:

        organism_label = st.selectbox(

            "생물 종",

            list(ORGANISMS.keys()),

            index=0

        )

    search_clicked = st.form_submit_button(

        "🔎 단백질 검색",

        type="primary",

        use_container_width=True

    )


if search_clicked:

    for key in (
        "uniprot_hits",
        "alphafold_models",
        "loaded_structure"
    ):

        st.session_state.pop(key, None)

    try:

        with st.spinner(
            "UniProt에서 단백질을 검색하고 있습니다..."
        ):

            hits = search_uniprot(
                search_term,
                ORGANISMS[organism_label]
            )

        st.session_state["uniprot_hits"] = hits

        if not hits:

            st.warning(
                "검색 결과가 없습니다. 이름을 짧게 입력하거나 "
                "UniProt ID를 직접 입력해 보세요."
            )

    except Exception as e:

        st.error(
            f"UniProt 검색 오류: {e}"
        )


# ------------------------------------------------------------
# 10. UniProt 검색 결과
# ------------------------------------------------------------

hits = st.session_state.get(
    "uniprot_hits", []
)

if hits:

    st.divider()

    st.subheader(
        "1. UniProt 검색 결과"
    )

    hits_df = pd.DataFrame([

        {

            "단백질 이름": h["name"],

            "UniProt ID": h["accession"],

            "유전자": h["gene"],

            "생물 종": h["organism"],

            "아미노산 수": h["length"],

        }

        for h in hits

    ])

    st.dataframe(

        hits_df,

        use_container_width=True,

        hide_index=True,

        key="uniprot_results_table"

    )

    labels = [

        f"{h['name']} | {h['accession']} | {h['organism']}"

        for h in hits

    ]

    selected_label = st.selectbox(

        "구조를 확인할 단백질을 선택하세요",

        labels,

        key="selected_uniprot_hit"

    )

    selected = hits[
        labels.index(selected_label)
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "UniProt ID",
        selected["accession"]
    )

    c2.metric(
        "아미노산 수",
        f"{selected['length']:,}"
    )

    c3.metric(
        "생물 종",
        selected["organism"]
    )

    with st.expander("아미노산 서열 확인"):

        st.code(
            selected["sequence"]
            or "서열 정보가 없습니다."
        )

    if st.button(

        "2. 선택한 단백질의 AlphaFold 모델 조회",

        type="primary",

        key="get_models_button"

    ):

        try:

            with st.spinner(
                "AlphaFold Database API를 조회하고 있습니다..."
            ):

                models = get_alphafold_models(
                    selected["accession"]
                )

            st.session_state[
                "alphafold_models"
            ] = models

            st.session_state[
                "alphafold_accession"
            ] = selected["accession"]

            st.session_state.pop(
                "loaded_structure",
                None
            )

            if not models:

                st.warning(
                    "이 단백질의 AlphaFold 예측 구조를 찾지 못했습니다."
                )

        except Exception as e:

            st.error(
                f"AlphaFold API 오류: {e}"
            )


# ------------------------------------------------------------
# 11. AlphaFold 모델 선택
# ------------------------------------------------------------

models = st.session_state.get(
    "alphafold_models",
    []
)

if models:

    st.divider()

    st.subheader(
        "2. AlphaFold 예측 모델 선택"
    )

    model_labels = [

        (
            f"{m['model_id']} | "
            f"v{m['version'] or '?'} | "
            f"서열 {m['start']}–{m['end']}"
        )

        for m in models

    ]

    chosen_label = st.selectbox(

        "조회할 예측 모델",

        model_labels,

        key="chosen_af_model"

    )

    chosen = models[
        model_labels.index(chosen_label)
    ]

    c1, c2 = st.columns(2)

    metric = chosen["global_metric"]

    c1.metric(

        "전체 구조 신뢰도 관련 지표",

        (
            f"{metric:.2f}"
            if isinstance(metric, (int, float))
            else "정보 없음"
        )

    )

    c2.metric(

        "모델 서열 길이",

        f"{len(chosen['sequence']):,} residues"

    )

    st.caption(
        "전체 지표는 AlphaFold API가 제공하는 구조 신뢰도 관련 값이며, "
        "실험으로 측정한 정확도나 결합 친화도는 아닙니다."
    )

    if st.button(

        "3. 3차원 구조 다운로드 및 분석",

        type="primary",

        key="load_structure_button"

    ):

        try:

            with st.spinner(
                "구조 파일을 다운로드하고 계산하고 있습니다..."
            ):

                structure_text, fmt, source_url = (
                    download_structure(
                        chosen["pdb_url"],
                        chosen["cif_url"]
                    )
                )

                result = analyze_structure(

                    structure_text,

                    fmt,

                    surface_points=100,

                    contact_cutoff=8.0

                )

            st.session_state[
                "loaded_structure"
            ] = {

                "accession": chosen["accession"],

                "model_id": chosen["model_id"],

                "model": chosen,

                "text": structure_text,

                "format": fmt,

                "url": source_url,

                "result": result,

            }

            st.success(
                "구조 다운로드와 분석이 완료되었습니다."
            )

        except Exception as e:

            st.error(
                f"구조 다운로드 또는 분석 오류: {e}"
            )


# ------------------------------------------------------------
# 12. 구조 분석 결과
# ------------------------------------------------------------

loaded = st.session_state.get(
    "loaded_structure"
)

if loaded:

    result = loaded["result"]

    rdf = result["residue_df"]

    cdf = result["contact_df"]

    st.divider()

    st.header(
        "3. 단백질 구조 및 수학적 분석 결과"
    )

    st.write(
        f"단백질: **{loaded['accession']}** · "
        f"모델: **{loaded['model_id']}** · "
        f"파일: **{loaded['format'].upper()}**"
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "분석 아미노산",
        f"{len(rdf):,}개"
    )

    m2.metric(
        "Cα 원자",
        f"{result['n_ca']:,}개"
    )

    m3.metric(
        "전체 SASA",
        f"{result['total_sasa']:.1f} Å²"
    )

    m4.metric(
        "평균 pLDDT",
        (
            f"{result['mean_plddt']:.1f}"
            if result["mean_plddt"] is not None
            else "정보 없음"
        )
    )

    t1, t2, t3, t4 = st.tabs([

        "① 3차원 구조",

        "② 공간좌표·거리",

        "③ 표면적·적분",

        "④ 변화율·신뢰도"

    ])

    # --------------------------------------------------------
    # ① 3차원 구조
    # --------------------------------------------------------

    with t1:

        st.subheader(
            "AlphaFold 예측 3차원 구조"
        )

        st.write(
            "각 점은 아미노산의 Cα 원자를 나타내며, "
            "색은 해당 위치의 pLDDT 값을 나타냅니다."
        )

        st.plotly_chart(

            make_3d_plot(result),

            use_container_width=True,

            key="protein_3d_plot"

        )

        ext = (
            "pdb"
            if loaded["format"] == "pdb"
            else "cif"
        )

        st.download_button(

            f"예측 구조 파일 다운로드 ({ext.upper()})",

            data=loaded["text"],

            file_name=f"{loaded['model_id']}.{ext}",

            mime="text/plain",

            key="download_structure_file"

        )

        st.caption(
            f"구조 파일 출처: {loaded['url']}"
        )

    # --------------------------------------------------------
    # ② 공간좌표 및 거리 분석
    # --------------------------------------------------------

    with t2:

        st.subheader(
            "공간좌표와 Cα 원자 간 거리 분석"
        )

        st.latex(
            r"d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2+(z_2-z_1)^2}"
        )

        st.write(
            "각 아미노산의 Cα 원자 좌표를 이용해 "
            "두 잔기 사이의 3차원 거리를 계산했습니다."
        )

        dist_fig, step = make_distance_heatmap(
            result
        )

        st.plotly_chart(

            dist_fig,

            use_container_width=True,

            key="ca_distance_heatmap"

        )

        if step > 1:

            st.caption(
                f"표시 속도를 위해 히트맵만 {step}개 잔기 간격으로 표시했습니다. "
                "거리 계산은 전체 좌표를 사용했습니다."
            )

        st.markdown(
            "#### 가까운 아미노산 쌍"
        )

        st.caption(
            "기본 기준은 Cα 거리 8 Å 이하입니다. "
            "같은 체인에서 서열상 3개 이하 잔기 차이인 이웃은 제외했습니다."
        )

        st.metric(
            "접촉 잔기 쌍",
            f"{len(cdf):,}쌍"
        )

        if cdf.empty:

            st.info(
                "설정한 기준에서 접촉 잔기 쌍이 없습니다."
            )

        else:

            st.dataframe(

                cdf.head(100),

                use_container_width=True,

                hide_index=True,

                key="contact_pairs_table"

            )

            st.download_button(

                "접촉 잔기 쌍 CSV 저장",

                cdf.to_csv(
                    index=False,
                    encoding="utf-8-sig"
                ),

                file_name=f"{loaded['accession']}_contacts.csv",

                mime="text/csv",

                key="download_contacts"

            )

    # --------------------------------------------------------
    # ③ SASA 및 적분
    # --------------------------------------------------------

    with t3:

        st.subheader(
            "잔기별 용매 접근 가능 표면적(SASA)"
        )

        st.write(
            "Shrake–Rupley 알고리즘으로 각 잔기의 "
            "용매에 노출된 표면적을 근사했습니다."
        )

        sasa_fig = px.line(

            rdf,

            x="순번",

            y="SASA (Å²)",

            hover_data=["잔기", "pLDDT"],

            title="아미노산 잔기별 SASA",

            labels={
                "순번": "아미노산 순번",
                "SASA (Å²)": "표면적 (Å²)"
            }

        )

        st.plotly_chart(

            sasa_fig,

            use_container_width=True,

            key="residue_sasa_plot"

        )

        st.metric(

            "전체 용매 접근 가능 표면적",

            f"{result['total_sasa']:.2f} Å²"

        )

        st.markdown(
            "#### 정적분과 연결: 표면적의 누적 합"
        )

        st.latex(
            r"S(n)=\sum_{i=1}^{n}s_i"
        )

        st.write(
            "sᵢ는 i번째 잔기의 SASA입니다. "
            "잔기별 표면적을 순서대로 합산하는 과정은 "
            "작은 넓이를 누적한다는 적분의 원리와 연결됩니다. "
            "컴퓨터에서는 연속 적분 대신 이산적인 합을 계산합니다."
        )

        cumulative_fig = px.line(

            rdf,

            x="순번",

            y="누적 SASA (Å²)",

            hover_data=["잔기"],

            title="잔기 순서에 따른 누적 표면적",

            labels={
                "순번": "잔기 순번 n",
                "누적 SASA (Å²)": "누적 표면적 (Å²)"
            }

        )

        st.plotly_chart(

            cumulative_fig,

            use_container_width=True,

            key="cumulative_sasa_plot"

        )

        st.dataframe(

            rdf[
                [
                    "순번",
                    "잔기",
                    "SASA (Å²)",
                    "누적 SASA (Å²)"
                ]
            ],

            use_container_width=True,

            hide_index=True,

            key="sasa_values_table"

        )

        st.download_button(

            "잔기별 SASA CSV 저장",

            rdf.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name=f"{loaded['accession']}_sasa.csv",

            mime="text/csv",

            key="download_sasa"

        )

    # --------------------------------------------------------
    # ④ 변화율 및 신뢰도
    # --------------------------------------------------------

    with t4:

        st.subheader(
            "누적 표면적의 변화율 분석"
        )

        st.write(
            "누적 표면적 S(n)의 잔기 순번에 따른 변화량을 계산합니다. "
            "잔기 순번 간격이 1이면 유한차분은 해당 잔기의 SASA와 같습니다."
        )

        st.latex(
            r"\frac{\Delta S}{\Delta n}"
            r"\approx\frac{S(n)-S(n-1)}{1}=s_n"
        )

        derivative_fig = px.line(

            rdf,

            x="순번",

            y="누적 SASA 변화량/잔기",

            hover_data=["잔기"],

            title="누적 표면적의 잔기별 변화량",

            labels={
                "순번": "잔기 순번 n",
                "누적 SASA 변화량/잔기": "잔기당 표면적 변화량 (Å²)"
            }

        )

        st.plotly_chart(

            derivative_fig,

            use_container_width=True,

            key="sasa_difference_plot"

        )

        st.divider()

        st.subheader(
            "AI 구조 예측 신뢰도: pLDDT"
        )

        st.write(
            "AlphaFold PDB 파일에서는 원자의 B-factor 값에 "
            "pLDDT가 기록됩니다. 이는 예측 구조의 국소 신뢰도 지표이지, "
            "실험적 정확도나 기능을 직접 증명하는 값은 아닙니다."
        )

        conf = rdf.dropna(
            subset=["pLDDT"]
        )

        if conf.empty:

            st.info(
                "pLDDT 값을 읽을 수 없습니다."
            )

        else:

            conf_fig = px.line(

                conf,

                x="순번",

                y="pLDDT",

                hover_data=["잔기"],

                title="아미노산 위치별 pLDDT"

            )

            conf_fig.update_yaxes(
                range=[0, 100]
            )

            st.plotly_chart(

                conf_fig,

                use_container_width=True,

                key="plddt_plot"

            )

            bands = pd.DataFrame({

                "구간": [
                    "매우 낮음 (<50)",
                    "낮음 (50–70)",
                    "높음 (70–90)",
                    "매우 높음 (≥90)"
                ],

                "잔기 수": [

                    int(
                        (conf["pLDDT"] < 50).sum()
                    ),

                    int(
                        (
                            (conf["pLDDT"] >= 50)
                            & (conf["pLDDT"] < 70)
                        ).sum()
                    ),

                    int(
                        (
                            (conf["pLDDT"] >= 70)
                            & (conf["pLDDT"] < 90)
                        ).sum()
                    ),

                    int(
                        (conf["pLDDT"] >= 90).sum()
                    )

                ]

            })

            st.dataframe(

                bands,

                use_container_width=True,

                hide_index=True,

                key="plddt_summary_table"

            )

    st.divider()

    st.caption(
        "자료 출처: UniProt REST API 및 AlphaFold Protein Structure Database API. "
        "예측 구조는 실험 구조와 다를 수 있습니다."
    )


# ------------------------------------------------------------
# 13. 앱의 범위와 연구상 주의사항
# ------------------------------------------------------------

st.divider()

st.subheader(
    "앱의 범위와 주의사항"
)

st.write(
    "이 앱은 단백질 이름으로 UniProt 항목을 검색하고, "
    "해당 accession에 연결된 AlphaFold Database의 기존 예측 구조를 "
    "가져와 시각화하고 분석합니다. "
    "임의의 새 아미노산 서열을 즉석에서 예측하는 엔진은 아닙니다."
)

st.write(
    "AlphaFold Database의 일반적인 예측 모델은 단일 단백질 모델일 수 있습니다. "
    "예를 들어 TNF-α 단량체 모델이 TNF-α 삼량체나 "
    "항체와 결합한 복합체 구조를 뜻하지는 않습니다. "
    "항원-항체 복합체를 분석하려면 별도의 복합체 구조 예측 "
    "또는 실험 구조가 필요합니다."
)

st.write(
    "SASA 잔기별 누적 합은 표면적의 이산적인 합산입니다. "
    "유한차분은 연속 미분을 이산 데이터로 근사하는 방법입니다. "
    "이 결과만으로 결합 친화도, 안정성 또는 치료 효과를 확정할 수 없습니다."
)
