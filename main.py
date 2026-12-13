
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


# ============================================================
# 1. 앱 기본 설정
# ============================================================

st.set_page_config(
    page_title="Protein 3D Shape & Calculus Analyzer",
    page_icon="🧬",
    layout="wide",
)

UNIPROT_SEARCH_URL = (
    "https://rest.uniprot.org/uniprotkb/search"
)

ALPHAFOLD_API_URL = (
    "https://alphafold.ebi.ac.uk/api/prediction"
)

ORGANISMS = {
    "사람 (Homo sapiens)": "9606",
    "생쥐 (Mus musculus)": "10090",
    "랫트 (Rattus norvegicus)": "10116",
    "대장균 (Escherichia coli)": "562",
    "전체 생물종": None,
}

# 원자 반데르발스 반지름의 근사값 (Å)
VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "SE": 1.90,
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


# ============================================================
# 2. UniProt API : 단백질 이름 검색
# ============================================================

def parse_uniprot_entry(entry):

    description = entry.get(
        "proteinDescription", {}
    )

    name = (
        description.get("recommendedName", {})
        .get("fullName", {})
        .get("value")
    )

    if not name:

        alternatives = description.get(
            "alternativeNames", []
        )

        if alternatives:

            name = (
                alternatives[0]
                .get("fullName", {})
                .get("value")
            )

    genes = [
        item.get("geneName", {}).get("value", "")
        for item in entry.get("genes", [])
    ]

    genes = [
        gene for gene in genes if gene
    ]

    sequence = entry.get("sequence", {})

    return {

        "accession": entry.get(
            "primaryAccession", ""
        ),

        "name": name or entry.get(
            "uniProtkbId", "이름 미상"
        ),

        "gene": (
            ", ".join(genes)
            if genes else "정보 없음"
        ),

        "organism": entry.get(
            "organism", {}
        ).get(
            "scientificName", "정보 없음"
        ),

        "length": sequence.get("length", 0),

        "sequence": sequence.get("value", ""),

    }


@st.cache_data(ttl=3600, show_spinner=False)
def search_uniprot(
    term,
    organism_id,
    limit=20
):

    term = term.strip()

    if not term:
        return []

    normalized = re.sub(
        r"[^a-z0-9]",
        "",
        term.lower()
    )

    # TNF-alpha 검색의 정확도를 높임
    if normalized in {
        "tnf",
        "tnfalpha",
        "tumornecrosisfactor",
        "tumornecrosisfactoralpha"
    }:

        queries = [
            "gene:TNF",
            'protein_name:"tumor necrosis factor"'
        ]

    elif re.fullmatch(
        r"[A-Z0-9]{6,10}",
        term.upper()
    ):

        queries = [
            f"accession:{term.upper()}"
        ]

    else:

        safe_term = term.replace('"', "")

        queries = [
            f'protein_name:"{safe_term}"',
            f"gene:{safe_term}"
        ]

    headers = {
        "Accept": "application/json",
        "User-Agent": "Protein3DShapeAnalyzer/1.0"
    }

    fields = (
        "accession,id,protein_name,"
        "gene_names,organism_name,length,sequence"
    )

    found = {}
    errors = []

    for query_part in queries:

        query = f"({query_part})"

        if organism_id:

            query += (
                f" AND organism_id:{organism_id}"
            )

        params = {
            "query": query,
            "format": "json",
            "size": limit,
            "fields": fields
        }

        try:

            response = requests.get(
                UNIPROT_SEARCH_URL,
                params=params,
                headers=headers,
                timeout=30
            )

            response.raise_for_status()

            for item in response.json().get(
                "results", []
            ):

                parsed = parse_uniprot_entry(item)

                if parsed["accession"]:

                    found[
                        parsed["accession"]
                    ] = parsed

            if found:
                break

        except (
            requests.RequestException,
            ValueError,
            KeyError
        ) as exc:

            errors.append(str(exc))

    if not found and errors:

        raise RuntimeError(
            "UniProt 검색 실패: "
            + " / ".join(errors)
        )

    return list(found.values())


# ============================================================
# 3. AlphaFold Database API
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_alphafold_models(accession):

    response = requests.get(

        f"{ALPHAFOLD_API_URL}/{accession}",

        headers={
            "Accept": "application/json"
        },

        timeout=30

    )

    if response.status_code == 404:
        return []

    response.raise_for_status()

    payload = response.json()

    if isinstance(payload, dict):

        payload = [payload]

    models = []

    for rec in payload:

        models.append({

            "model_id": (
                rec.get("modelEntityId")
                or rec.get("entryId")
                or "모델 ID 미상"
            ),

            "sequence": (
                rec.get("sequence")
                or rec.get("uniprotSequence")
                or ""
            ),

            "start": (
                rec.get("sequenceStart")
                or rec.get("uniprotStart")
                or 1
            ),

            "end": (
                rec.get("sequenceEnd")
                or rec.get("uniprotEnd")
                or 0
            ),

            "version": rec.get("latestVersion"),

            "global_metric": (
                rec.get("globalMetricValue")
            ),

            "pdb_url": rec.get("pdbUrl"),

            "cif_url": rec.get("cifUrl"),

            "plddt_url": rec.get("plddtDocUrl"),

            "pae_url": rec.get("paeDocUrl"),

        })

    models.sort(

        key=lambda x: x.get("version") or 0,

        reverse=True

    )

    return models


# ============================================================
# 4. 3차원 구조 파일 다운로드
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def download_structure(
    pdb_url,
    cif_url
):

    candidates = [

        (cif_url, "cif"),

        (pdb_url, "pdb")

    ]

    for url, fmt in candidates:

        if not url:
            continue

        try:

            response = requests.get(
                url,
                timeout=60
            )

            response.raise_for_status()

            if response.text.strip():

                return (
                    response.text,
                    fmt,
                    url
                )

        except requests.RequestException:

            continue

    raise RuntimeError(
        "구조 파일을 다운로드하지 못했습니다."
    )


# ============================================================
# 5. PDB / mmCIF 구조 읽기
# ============================================================

def parse_model(
    structure_text,
    file_format
):

    if file_format == "cif":

        parser = MMCIFParser(
            QUIET=True,
            auth_chains=True,
            auth_residues=True
        )

    else:

        parser = PDBParser(
            QUIET=True
        )

    structure = parser.get_structure(

        "protein",

        io.StringIO(structure_text)

    )

    models = list(
        structure.get_models()
    )

    if not models:

        raise ValueError(
            "구조 파일에 모델이 없습니다."
        )

    return models[0]


# ============================================================
# 6. 단백질 원자 좌표 및 반지름 추출
# ============================================================

def get_heavy_atom_data(model):

    coords = []
    radii = []

    for chain in model:

        for residue in chain:

            if not is_aa(
                residue,
                standard=False
            ):

                continue

            for atom in residue:

                element = (
                    atom.element or ""
                ).strip().upper()

                # 수소 원자는 제외
                if element in {"H", "D"}:
                    continue

                if not element:

                    element = (
                        atom.get_name()[0].upper()
                    )

                coords.append(
                    np.asarray(
                        atom.coord,
                        dtype=float
                    )
                )

                radii.append(
                    VDW_RADII.get(
                        element,
                        1.70
                    )
                )

    if not coords:

        raise ValueError(
            "분석할 단백질 원자를 찾지 못했습니다."
        )

    return (
        np.asarray(coords),
        np.asarray(radii)
    )


# ============================================================
# 7. C-alpha 좌표 및 아미노산 정보 추출
# ============================================================

def extract_residue_table(model):

    rows = []

    ca_coords = []
    ca_labels = []
    plddt = []

    counter = 0

    aa_map = {

        "ALA": "A", "ARG": "R",
        "ASN": "N", "ASP": "D",
        "CYS": "C", "GLN": "Q",
        "GLU": "E", "GLY": "G",
        "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K",
        "MET": "M", "PHE": "F",
        "PRO": "P", "SER": "S",
        "THR": "T", "TRP": "W",
        "TYR": "Y", "VAL": "V",
        "MSE": "M",

    }

    for chain in model:

        for residue in chain:

            if not is_aa(
                residue,
                standard=False
            ):

                continue

            if "CA" not in residue:
                continue

            counter += 1

            ca = residue["CA"]

            aa = aa_map.get(
                residue.resname.upper(),
                "X"
            )

            number = residue.id[1]

            label = (
                f"{chain.id}:{aa}{number}"
            )

            confidence = float(
                ca.bfactor
            )

            ca_coords.append(
                np.asarray(
                    ca.coord,
                    dtype=float
                )
            )

            ca_labels.append(label)

            plddt.append(confidence)

            rows.append({

                "순번": counter,

                "체인": chain.id,

                "잔기 번호": number,

                "잔기": label,

                "아미노산": aa,

                "pLDDT": confidence

            })

    if not ca_coords:

        raise ValueError(
            "C-alpha 원자를 찾지 못했습니다."
        )

    return (

        pd.DataFrame(rows),

        np.asarray(ca_coords),

        ca_labels,

        np.asarray(plddt)

    )


# ============================================================
# 8. PCA를 활용한 3차원 방향 설정
# ============================================================

def choose_orientation(
    coords,
    axis_choice
):

    center = coords.mean(axis=0)

    centered = coords - center

    if axis_choice == "가장 긴 주축 (PCA)":

        _, _, vt = np.linalg.svd(
            centered,
            full_matrices=False
        )

        basis = vt

        axis_index = 0

        axis_name = "가장 길게 퍼진 주축"

    else:

        basis = np.eye(3)

        axis_index = {
            "X축": 0,
            "Y축": 1,
            "Z축": 2
        }[axis_choice]

        axis_name = axis_choice

    transformed = (
        centered @ basis.T
    )

    return (
        transformed,
        axis_index,
        axis_name
    )


# ============================================================
# 9. 3차원 구조를 voxel로 분할
# ============================================================

def calculate_cross_sections(
    atom_coords,
    atom_radii,
    voxel_size,
    axis_choice,
    max_voxels=1_300_000
):

    # 3차원 좌표를 분석 방향에 맞게 회전
    transformed, axis_index, axis_name = (
        choose_orientation(
            atom_coords,
            axis_choice
        )
    )

    max_radius = float(
        np.max(atom_radii)
    )

    spacing = float(voxel_size)

    # 원자 구의 크기를 포함하도록 계산 범위 설정
    mins = (
        transformed.min(axis=0)
        - max_radius
        - spacing
    )

    maxs = (
        transformed.max(axis=0)
        + max_radius
        + spacing
    )

    shape = np.ceil(
        (maxs - mins) / spacing
    ).astype(int)

    shape = np.maximum(
        shape,
        1
    )

    # 메모리 제한을 초과하면 격자 간격 자동 조정
    total = int(
        np.prod(shape)
    )

    if total > max_voxels:

        factor = (
            total / max_voxels
        ) ** (1 / 3)

        spacing *= factor * 1.03

        mins = (
            transformed.min(axis=0)
            - max_radius
            - spacing
        )

        maxs = (
            transformed.max(axis=0)
            + max_radius
            + spacing
        )

        shape = np.ceil(
            (maxs - mins) / spacing
        ).astype(int)

        shape = np.maximum(
            shape,
            1
        )

    while int(np.prod(shape)) > max_voxels:

        spacing *= 1.15

        mins = (
            transformed.min(axis=0)
            - max_radius
            - spacing
        )

        maxs = (
            transformed.max(axis=0)
            + max_radius
            + spacing
        )

        shape = np.ceil(
            (maxs - mins) / spacing
        ).astype(int)

        shape = np.maximum(
            shape,
            1
        )

    axes = [

        mins[i]
        + (np.arange(shape[i]) + 0.5) * spacing

        for i in range(3)

    ]

    # True인 부분은 원자가 차지하는 공간
    occupied = np.zeros(
        tuple(shape),
        dtype=bool
    )

    # 각 원자를 반데르발스 구로 표현
    for coord, radius in zip(
        transformed,
        atom_radii
    ):

        low = np.floor(
            (coord - radius - mins) / spacing
        ).astype(int)

        high = np.ceil(
            (coord + radius - mins) / spacing
        ).astype(int)

        low = np.maximum(
            low,
            0
        )

        high = np.minimum(
            high,
            shape - 1
        )

        if np.any(high < low):
            continue

        xs = axes[0][
            low[0]:high[0] + 1
        ]

        ys = axes[1][
            low[1]:high[1] + 1
        ]

        zs = axes[2][
            low[2]:high[2] + 1
        ]

        dx2 = (
            xs[:, None, None] - coord[0]
        ) ** 2

        dy2 = (
            ys[None, :, None] - coord[1]
        ) ** 2

        dz2 = (
            zs[None, None, :] - coord[2]
        ) ** 2

        inside = (
            dx2 + dy2 + dz2
        ) <= radius ** 2

        ix = slice(
            low[0],
            high[0] + 1
        )

        iy = slice(
            low[1],
            high[1] + 1
        )

        iz = slice(
            low[2],
            high[2] + 1
        )

        occupied[
            ix, iy, iz
        ] |= inside

    # 선택한 절단 방향을 제외한 두 축의 합산
    plane_axes = [
        i for i in range(3)
        if i != axis_index
    ]

    # 각 단면의 넓이 = 차지한 voxel 수 × 한 voxel의 넓이
    area_per_slice = (
        occupied.sum(
            axis=tuple(plane_axes)
        ) * spacing ** 2
    )

    axis_positions = axes[axis_index]

    nonzero = np.where(
        area_per_slice > 0
    )[0]

    if len(nonzero) == 0:

        raise ValueError(
            "단백질 부피를 구성하는 격자를 찾지 못했습니다."
        )

    first = int(nonzero[0])

    last = int(nonzero[-1])

    area = area_per_slice[
        first:last + 1
    ].astype(float)

    x = axis_positions[
        first:last + 1
    ]

    # 정적분의 리만 합 근사
    volume = float(
        np.sum(area) * spacing
    )

    # 수치 미분
    if len(area) >= 3:

        derivative = np.gradient(
            area,
            x,
            edge_order=2
        )

    elif len(area) == 2:

        derivative = np.gradient(
            area,
            x
        )

    else:

        derivative = np.array([np.nan])

    # voxel 개수로 계산한 부피와 비교
    voxel_volume = float(
        occupied.sum() * spacing ** 3
    )

    return {

        "occupied": occupied,

        "axes": axes,

        "area_all": area_per_slice.astype(float),

        "x_all": axis_positions,

        "area": area,

        "x": x,

        "derivative": np.asarray(derivative),

        "volume": volume,

        "voxel_volume": voxel_volume,

        "spacing": spacing,

        "shape": tuple(
            int(v) for v in shape
        ),

        "voxel_count": int(
            occupied.sum()
        ),

        "axis_index": axis_index,

        "axis_name": axis_name,

        "plane_axes": plane_axes,

        "first_index": first,

        "last_index": last

    }


# ============================================================
# 10. SASA 계산 (보조 분석)
# ============================================================

def calculate_sasa(
    model,
    n_points=100
):

    protein_model = copy.deepcopy(
        model
    )

    for chain in list(protein_model):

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

    if not list(
        protein_model.get_atoms()
    ):

        return None, pd.DataFrame()

    ShrakeRupley(
        n_points=n_points
    ).compute(
        protein_model,
        level="R"
    )

    rows = []

    for chain in protein_model:

        for residue in chain:

            if not is_aa(
                residue,
                standard=False
            ):

                continue

            rows.append({

                "체인": chain.id,

                "잔기 번호": residue.id[1],

                "아미노산": residue.resname,

                "SASA (Å²)": float(
                    getattr(residue, "sasa", 0.0)
                )

            })

    table = pd.DataFrame(rows)

    total = (

        float(table["SASA (Å²)"].sum())

        if not table.empty

        else None

    )

    return total, table


# ============================================================
# 11. 3차원 단백질 시각화
# ============================================================

def make_3d_figure(
    coords,
    labels,
    plddt
):

    fig = go.Figure()

    fig.add_trace(

        go.Scatter3d(

            x=coords[:, 0],

            y=coords[:, 1],

            z=coords[:, 2],

            mode="lines+markers",

            line={
                "color": "#94A3B8",
                "width": 4
            },

            marker={

                "size": 3,

                "color": plddt,

                "colorscale": "RdYlGn",

                "cmin": 0,

                "cmax": 100,

                "colorbar": {
                    "title": "pLDDT"
                }

            },

            text=labels,

            customdata=plddt,

            hovertemplate=(
                "%{text}<br>"
                "pLDDT: %{customdata:.1f}"
                "<extra></extra>"
            ),

            name="Cα 원자"

        )

    )

    fig.update_layout(

        title="AlphaFold 예측 구조 (Cα backbone)",

        height=620,

        scene={

            "xaxis_title": "X (Å)",

            "yaxis_title": "Y (Å)",

            "zaxis_title": "Z (Å)",

            "aspectmode": "data"

        },

        margin={
            "l": 0,
            "r": 0,
            "b": 0,
            "t": 50
        }

    )

    return fig


# ============================================================
# 12. 화면 제목 및 검색
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🧬 Protein 3D Shape & Calculus Analyzer'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    '단백질 검색 · 3차원 구조 시각화 · '
    '정적분을 통한 부피 계산 · 미분을 통한 형태 분석'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "이 앱은 AlphaFold Database에 이미 등록된 예측 구조를 가져옵니다. "
    "새로운 아미노산 서열을 앱 안에서 처음부터 예측하지는 않습니다."
)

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

    submitted = st.form_submit_button(

        "🔎 단백질 검색",

        type="primary",

        use_container_width=True

    )

if submitted:

    for key in (
        "uniprot_hits",
        "alphafold_models",
        "loaded_data"
    ):

        st.session_state.pop(
            key,
            None
        )

    try:

        with st.spinner(
            "UniProt에서 단백질 정보를 검색하고 있습니다..."
        ):

            hits = search_uniprot(
                search_term,
                ORGANISMS[organism_label]
            )

        st.session_state[
            "uniprot_hits"
        ] = hits

        if not hits:

            st.warning(
                "검색 결과가 없습니다. TNF-alpha의 경우 "
                "P01375를 직접 입력해 보세요."
            )

    except Exception as exc:

        st.error(str(exc))


# ============================================================
# 13. UniProt 검색 결과
# ============================================================

hits = st.session_state.get(
    "uniprot_hits",
    []
)

if hits:

    st.divider()

    st.subheader(
        "1. UniProt 검색 결과"
    )

    search_table = pd.DataFrame([

        {

            "단백질 이름": h["name"],

            "UniProt ID": h["accession"],

            "유전자": h["gene"],

            "생물 종": h["organism"],

            "아미노산 수": h["length"]

        }

        for h in hits

    ])

    st.dataframe(

        search_table,

        use_container_width=True,

        hide_index=True,

        key="uniprot_search_table"

    )

    options = [

        (
            f"{h['name']} | "
            f"{h['accession']} | "
            f"{h['organism']}"
        )

        for h in hits

    ]

    selected_label = st.selectbox(

        "구조를 확인할 단백질을 선택하세요",

        options,

        key="selected_protein"

    )

    selected = hits[
        options.index(selected_label)
    ]

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "UniProt ID",
        selected["accession"]
    )

    m2.metric(
        "아미노산 수",
        f"{selected['length']:,}개"
    )

    m3.metric(
        "생물 종",
        selected["organism"]
    )

    with st.expander(
        "아미노산 서열 확인"
    ):

        st.code(
            selected["sequence"]
            or "서열 정보가 없습니다."
        )

    if st.button(

        "2. AlphaFold 예측 모델 조회",

        type="primary",

        key="lookup_alphafold"

    ):

        try:

            with st.spinner(
                "AlphaFold Database API 조회 중..."
            ):

                models = get_alphafold_models(
                    selected["accession"]
                )

            st.session_state[
                "alphafold_models"
            ] = models

            st.session_state[
                "model_accession"
            ] = selected["accession"]

            st.session_state.pop(
                "loaded_data",
                None
            )

            if not models:

                st.warning(
                    "해당 단백질의 AlphaFold 예측 구조를 "
                    "찾지 못했습니다."
                )

        except Exception as exc:

            st.error(
                f"AlphaFold API 오류: {exc}"
            )


# ============================================================
# 14. AlphaFold 모델 선택 및 구조 분석 실행
# ============================================================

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
            f"버전 {m['version'] or '?'} | "
            f"잔기 {m['start']}–{m['end']}"
        )

        for m in models

    ]

    selected_model_label = st.selectbox(

        "분석할 모델",

        model_labels,

        key="selected_af_model"

    )

    model = models[
        model_labels.index(selected_model_label)
    ]

    c1, c2 = st.columns(2)

    metric = model["global_metric"]

    c1.metric(

        "전체 신뢰도 관련 지표",

        (
            f"{metric:.2f}"
            if isinstance(metric, (int, float))
            else "정보 없음"
        )

    )

    c2.metric(

        "모델 서열 길이",

        (
            f"{len(model['sequence']):,}개"
            if model["sequence"]
            else "정보 없음"
        )

    )

    st.caption(
        "전체 지표는 모델 관련 신뢰도 정보이며, "
        "실험으로 측정된 정확도나 생물학적 기능을 의미하지 않습니다."
    )

    st.markdown(
        "### 단백질을 자를 방향 및 계산 설정"
    )

    axis_choice = st.selectbox(

        "절단 방향",

        [
            "가장 긴 주축 (PCA)",
            "X축",
            "Y축",
            "Z축"
        ],

        index=0,

        key="slice_axis_choice",

        help=(
            "PCA는 단백질 원자 좌표가 "
            "가장 길게 퍼진 방향을 자동으로 찾습니다."
        )

    )

    voxel_size = st.slider(

        "격자 한 칸의 길이 (Å)",

        min_value=0.6,

        max_value=1.8,

        value=1.0,

        step=0.1,

        key="voxel_size",

        help=(
            "간격이 작을수록 정밀한 근사가 가능하지만 "
            "계산량이 증가합니다."
        )

    )

    if st.button(

        "3. 3차원 구조 다운로드 및 단면 분석",

        type="primary",

        key="download_and_analyze"

    ):

        try:

            with st.spinner(
                "구조 다운로드 및 3차원 격자 분석 중..."
            ):

                structure_text, fmt, source_url = (
                    download_structure(
                        model["pdb_url"],
                        model["cif_url"]
                    )
                )

                parsed_model = parse_model(
                    structure_text,
                    fmt
                )

                residue_df, ca_coords, ca_labels, plddt = (
                    extract_residue_table(
                        parsed_model
                    )
                )

                atom_coords, atom_radii = (
                    get_heavy_atom_data(
                        parsed_model
                    )
                )

                shape_result = calculate_cross_sections(

                    atom_coords,

                    atom_radii,

                    voxel_size,

                    axis_choice

                )

                sasa_total, sasa_table = calculate_sasa(
                    parsed_model,
                    n_points=100
                )

            st.session_state["loaded_data"] = {

                "protein": selected,

                "model": model,

                "structure_text": structure_text,

                "file_format": fmt,

                "source_url": source_url,

                "residue_df": residue_df,

                "ca_coords": ca_coords,

                "ca_labels": ca_labels,

                "plddt": plddt,

                "atom_count": len(atom_coords),

                "shape": shape_result,

                "sasa_total": sasa_total,

                "sasa_table": sasa_table,

            }

            st.success(
                "3차원 구조 다운로드와 수학적 분석이 완료되었습니다."
            )

        except Exception as exc:

            st.error(
                f"구조 분석 오류: {exc}"
            )


# ============================================================
# 15. 분석 결과 표시
# ============================================================

loaded = st.session_state.get(
    "loaded_data"
)

if loaded:

    result = loaded["shape"]

    protein = loaded["protein"]

    residue_df = loaded["residue_df"]

    st.divider()

    st.header(
        "3. 단백질 3차원 구조 및 수학적 분석"
    )

    st.write(
        f"**{protein['name']}** · "
        f"UniProt **{protein['accession']}** · "
        f"{protein['organism']} · "
        f"모델 **{loaded['model']['model_id']}**"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "아미노산 잔기",
        f"{len(residue_df):,}개"
    )

    b.metric(
        "분석 원자",
        f"{loaded['atom_count']:,}개"
    )

    c.metric(
        "근사 부피",
        f"{result['volume']:,.1f} Å³"
    )

    d.metric(
        "실제 격자 간격",
        f"{result['spacing']:.2f} Å"
    )

    tab1, tab2, tab3, tab4 = st.tabs([

        "① 3차원 구조",

        "② 단면 넓이와 부피 (적분)",

        "③ 단면 넓이 변화 (미분)",

        "④ SASA와 신뢰도"

    ])

    # ========================================================
    # TAB 1. 3차원 구조
    # ========================================================

    with tab1:

        st.subheader(
            "AlphaFold 예측 3차원 구조"
        )

        st.write(
            "각 점은 아미노산의 Cα 원자를 나타내며, "
            "색은 해당 위치의 pLDDT 값을 나타냅니다."
        )

        structure_fig = make_3d_figure(

            loaded["ca_coords"],

            loaded["ca_labels"],

            loaded["plddt"]

        )

        st.plotly_chart(

            structure_fig,

            use_container_width=True,

            key="protein_structure_3d"

        )

        extension = (
            "cif"
            if loaded["file_format"] == "cif"
            else "pdb"
        )

        st.download_button(

            "구조 파일 다운로드",

            data=loaded["structure_text"],

            file_name=(
                f"{protein['accession']}_alphafold.{extension}"
            ),

            mime="text/plain",

            key="download_original_structure"

        )

        st.caption(
            f"구조 파일 출처: {loaded['source_url']}"
        )

    # ========================================================
    # TAB 2. 정적분: 단면 넓이와 부피
    # ========================================================

    with tab2:

        st.subheader(
            "정적분을 이용한 단백질 부피 근사"
        )

        st.write(
            "단백질의 원자 주변을 반데르발스 구로 근사하고, "
            "3차원 공간을 작은 정육면체 격자로 나눕니다. "
            "각 위치에서 단백질이 차지하는 단면 넓이를 계산한 뒤 "
            "모든 단면의 넓이를 누적하여 부피를 구합니다."
        )

        st.latex(
            r"V=\int_a^b A(x)\,dx"
        )

        st.latex(
            r"V\approx\sum_{i=1}^{n}A(x_i)\Delta x"
        )

        area_fig = go.Figure()

        area_fig.add_trace(

            go.Scatter(

                x=result["x"],

                y=result["area"],

                mode="lines",

                fill="tozeroy",

                name="단면 넓이"

            )

        )

        area_fig.update_layout(

            title=(
                f"{result['axis_name']} 방향의 "
                "위치별 단면 넓이"
            ),

            xaxis_title="단면 위치 (Å)",

            yaxis_title="단면 넓이 (Å²)",

            height=430

        )

        st.plotly_chart(

            area_fig,

            use_container_width=True,

            key="cross_section_area_plot"

        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "단면 수",
            f"{len(result['area']):,}개"
        )

        c2.metric(
            "정적분 근사 부피",
            f"{result['volume']:,.1f} Å³"
        )

        c3.metric(
            "점유 voxel 수",
            f"{result['voxel_count']:,}개"
        )

        st.write(
            f"분석 방향: **{result['axis_name']}**"
        )

        st.write(
            f"격자 간격: **{result['spacing']:.2f} Å**"
        )

        st.write(
            f"3차원 격자 크기: **{result['shape']}**"
        )

        st.info(
            "부피는 단백질 원자들의 반데르발스 구가 차지하는 "
            "공간을 격자로 근사한 값입니다. "
            "정확한 실험 부피나 용매 배제 부피와 동일하지 않습니다."
        )

        st.markdown(
            "### 선택한 위치의 실제 단면 확인"
        )

        first = result["first_index"]

        last = result["last_index"]

        selected_index = st.slider(

            "단면 위치 번호",

            min_value=first,

            max_value=last,

            value=(first + last) // 2,

            key="selected_slice_index"

        )

        selected_area = float(
            result["area_all"][selected_index]
        )

        axis_value = float(
            result["x_all"][selected_index]
        )

        slice_data = np.take(

            result["occupied"],

            selected_index,

            axis=result["axis_index"]

        )

        p0, p1 = result["plane_axes"]

        slice_fig = go.Figure(

            data=go.Heatmap(

                z=slice_data.T.astype(int),

                x=result["axes"][p0],

                y=result["axes"][p1],

                colorscale=[

                    [0, "#F1F5F9"],

                    [1, "#2563EB"]

                ],

                showscale=False

            )

        )

        slice_fig.update_layout(

            title=(
                f"위치 {axis_value:.2f} Å의 단면 "
                "(파란색: 단백질이 차지하는 공간)"
            ),

            xaxis_title="단면 좌표 (Å)",

            yaxis_title="단면 좌표 (Å)",

            height=430

        )

        st.plotly_chart(

            slice_fig,

            use_container_width=True,

            key="selected_cross_section_heatmap"

        )

        st.metric(
            "선택한 단면의 넓이",
            f"{selected_area:.2f} Å²"
        )

        # 단면 데이터 다운로드
        cross_df = pd.DataFrame({

            "위치 (Å)": result["x"],

            "단면 넓이 (Å²)": result["area"]

        })

        st.dataframe(

            cross_df,

            use_container_width=True,

            hide_index=True,

            key="cross_section_data_table"

        )

        st.download_button(

            "단면 넓이 데이터 CSV 저장",

            data=cross_df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name=(
                f"{protein['accession']}_cross_sections.csv"
            ),

            mime="text/csv",

            key="download_cross_section_csv"

        )

    # ========================================================
    # TAB 3. 미분: 단면 넓이 변화율
    # ========================================================

    with tab3:

        st.subheader(
            "미분을 이용한 단면 넓이 변화율 분석"
        )

        st.write(
            "단면 넓이 A(x)가 위치에 따라 얼마나 빠르게 "
            "변화하는지 수치 미분으로 근사합니다."
        )

        st.latex(
            r"A'(x)\approx"
            r"\frac{A(x+\Delta x)-A(x)}{\Delta x}"
        )

        derivative = result["derivative"]

        derivative_df = pd.DataFrame({

            "위치 (Å)": result["x"],

            "단면 넓이 (Å²)": result["area"],

            "단면 넓이 변화율 (Å)": derivative

        })

        derivative_fig = go.Figure()

        derivative_fig.add_trace(

            go.Scatter(

                x=result["x"],

                y=derivative,

                mode="lines",

                name="A'(x) 근삿값"

            )

        )

        derivative_fig.add_hline(
            y=0,
            line_dash="dash"
        )

        derivative_fig.update_layout(

            title="위치에 따른 단면 넓이 변화율",

            xaxis_title="단면 위치 (Å)",

            yaxis_title="변화율 (Å²/Å = Å)",

            height=430

        )

        st.plotly_chart(

            derivative_fig,

            use_container_width=True,

            key="cross_section_derivative_plot"

        )

        valid = np.isfinite(
            derivative
        )

        if valid.any():

            max_growth_idx = int(
                np.nanargmax(derivative)
            )

            max_shrink_idx = int(
                np.nanargmin(derivative)
            )

            c1, c2 = st.columns(2)

            c1.metric(

                "가장 빠르게 넓어지는 위치",

                f"{result['x'][max_growth_idx]:.2f} Å",

                f"변화율 {derivative[max_growth_idx]:.2f} Å"

            )

            c2.metric(

                "가장 빠르게 좁아지는 위치",

                f"{result['x'][max_shrink_idx]:.2f} Å",

                f"변화율 {derivative[max_shrink_idx]:.2f} Å"

            )

        st.caption(
            "수치 미분은 격자 간격과 절단 방향에 영향을 받습니다. "
            "이 값은 단백질의 기하학적 형태 변화율이지, "
            "생물학적 기능이나 항체 결합력의 변화율은 아닙니다."
        )

        st.dataframe(

            derivative_df,

            use_container_width=True,

            hide_index=True,

            key="derivative_data_table"

        )

        st.download_button(

            "미분 분석 데이터 CSV 저장",

            data=derivative_df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name=(
                f"{protein['accession']}_area_derivative.csv"
            ),

            mime="text/csv",

            key="download_derivative_csv"

        )

    # ========================================================
    # TAB 4. SASA 및 pLDDT
    # ========================================================

    with tab4:

        st.subheader(
            "보조 분석: SASA와 구조 예측 신뢰도"
        )

        st.write(
            "SASA는 용매가 접근할 수 있는 단백질 표면적이며, "
            "pLDDT는 AlphaFold의 잔기별 국소 구조 예측 신뢰도입니다."
        )

        if loaded["sasa_total"] is not None:

            st.metric(

                "전체 용매 접근 가능 표면적",

                f"{loaded['sasa_total']:,.1f} Å²"

            )

        plddt_fig = px.line(

            residue_df,

            x="순번",

            y="pLDDT",

            hover_data=["잔기", "체인"],

            title="아미노산 위치별 pLDDT"

        )

        plddt_fig.update_yaxes(
            range=[0, 100]
        )

        st.plotly_chart(

            plddt_fig,

            use_container_width=True,

            key="residue_plddt_plot"

        )

        st.metric(

            "평균 pLDDT",

            f"{float(np.nanmean(loaded['plddt'])):.1f}"

        )

        st.caption(
            "pLDDT가 높다는 것은 해당 영역의 국소 구조 예측에 "
            "대한 신뢰도가 높다는 뜻이지, 실험적으로 구조가 "
            "확정되었다는 의미는 아닙니다."
        )

        if not loaded["sasa_table"].empty:

            st.dataframe(

                loaded["sasa_table"],

                use_container_width=True,

                hide_index=True,

                key="residue_sasa_table"

            )


# ============================================================
# 16. 앱의 범위와 연구상 주의사항
# ============================================================

st.divider()

st.subheader(
    "앱의 범위와 연구 해석 시 주의사항"
)

st.write(
    "이 앱은 단백질 이름으로 UniProt 항목을 검색하고, "
    "연결된 AlphaFold Database의 기존 예측 구조를 가져와 "
    "시각화하고 분석합니다. 새로운 아미노산 서열의 구조를 "
    "앱 안에서 처음부터 예측하는 기능은 아닙니다."
)

st.write(
    "부피는 원자 반데르발스 구의 합집합을 격자로 근사한 값이며, "
    "격자 간격에 따라 결과가 달라질 수 있습니다. "
    "격자 간격이 작아질수록 계산이 세밀해질 수 있지만 "
    "계산 시간과 메모리 사용량도 증가합니다."
)

st.write(
    "단면 넓이는 절단 방향에 따라 달라집니다. "
    "PCA 방향은 단백질이 가장 길게 퍼진 방향을 자동으로 찾습니다. "
    "서로 다른 단백질의 부피를 비교할 때는 동일한 격자 간격과 "
    "원자 반지름 기준을 사용해야 합니다."
)

st.write(
    "부피와 단면 넓이 변화율은 단백질의 기하학적 특성을 설명하는 "
    "수학적 지표입니다. 이 값만으로 단백질의 생물학적 기능, "
    "항체 결합 친화도 또는 치료 효과를 확정할 수 없습니다."
)

st.caption(
    "Data sources: UniProt REST API · AlphaFold Protein Structure Database. "
    "Analysis: Biopython · NumPy · SciPy · Plotly."
)
