
import io
import copy
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
import streamlit as st

from Bio.PDB import PDBParser, ShrakeRupley
from Bio.PDB.Polypeptide import is_aa
from Bio.Align import PairwiseAligner
from scipy.spatial import cKDTree


# =========================================================
# 1. 기본 설정
# =========================================================

st.set_page_config(
    page_title="Virtual Antibody Design & Evaluation",
    page_icon="🧬",
    layout="wide"
)

REFERENCE_ID = "4G3Y"

# 4G3Y의 PDB 파일상 체인 ID
REFERENCE_ANTIGEN = "C"
REFERENCE_HEAVY = "H"
REFERENCE_LIGHT = "L"

AA_MAP = {
    "ALA": "A", "ARG": "R", "ASN": "N",
    "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H",
    "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M"
}

VALID_AA = set("ACDEFGHIKLMNPQRSTVWYX")

st.markdown("""
<style>
.main-title {
    font-size: 2.2rem;
    font-weight: 800;
}
.subtitle {
    color: #64748b;
    font-size: 1rem;
}
.section-note {
    color: #64748b;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 2. PDB 구조 다운로드
# =========================================================

@st.cache_data(ttl=86400)
def download_reference():

    url = (
        f"https://files.rcsb.org/download/"
        f"{REFERENCE_ID}.pdb"
    )

    response = requests.get(
        url,
        timeout=30
    )

    response.raise_for_status()

    if "ATOM" not in response.text:
        raise ValueError(
            "PDB 파일에서 원자 좌표를 찾을 수 없습니다."
        )

    return response.text


# =========================================================
# 3. PDB 구조 읽기
# =========================================================

def parse_structure(pdb_text):

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        "protein_complex",
        io.StringIO(pdb_text)
    )

    models = list(structure.get_models())

    if not models:
        raise ValueError(
            "PDB 파일에서 구조를 읽지 못했습니다."
        )

    return models[0]


def get_chain_ids(model):

    return [chain.id for chain in model]


# =========================================================
# 4. 아미노산 서열 추출
# =========================================================

def clean_sequence(sequence):

    sequence = re.sub(
        r"\s+",
        "",
        sequence.upper()
    )

    invalid = set(sequence) - VALID_AA

    if invalid:
        raise ValueError(
            "올바르지 않은 아미노산 코드가 있습니다: "
            + ", ".join(sorted(invalid))
        )

    return sequence


def extract_sequence(chain):

    sequence = []

    for residue in chain:

        if is_aa(residue, standard=False):

            sequence.append(
                AA_MAP.get(
                    residue.resname.upper(),
                    "X"
                )
            )

    return "".join(sequence)


def compare_sequences(sequence1, sequence2):

    sequence1 = clean_sequence(sequence1)
    sequence2 = clean_sequence(sequence2)

    if not sequence1 or not sequence2:
        return None

    aligner = PairwiseAligner()

    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -4
    aligner.extend_gap_score = -0.5

    alignment = aligner.align(
        sequence1,
        sequence2
    )[0]

    indices = alignment.indices

    paired = [
        (i, j)
        for i, j in zip(
            indices[0],
            indices[1]
        )
        if i >= 0 and j >= 0
    ]

    if not paired:
        return None

    matches = sum(
        sequence1[i] == sequence2[j]
        for i, j in paired
    )

    identity = (
        matches / len(paired) * 100
    )

    coverage = (
        len(paired)
        / min(len(sequence1), len(sequence2))
        * 100
    )

    return identity, coverage


# =========================================================
# 5. 원자 좌표 추출
# =========================================================

def extract_atoms(chain):

    coordinates = []
    metadata = []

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

            # 수소 원자 제외
            if element in ("H", "D"):
                continue

            coordinates.append(
                atom.coord.astype(float)
            )

            insertion_code = (
                residue.id[2].strip()
            )

            residue_name = (
                f"{chain.id}:"
                f"{residue.resname}"
                f"{residue.id[1]}"
                f"{insertion_code}"
            )

            metadata.append({

                "residue": residue_name,

                "atom": atom.name

            })

    if not coordinates:

        return np.empty((0, 3)), []

    return np.array(coordinates), metadata


# =========================================================
# 6. 원자 간 거리와 접촉 아미노산 분석
# =========================================================

def calculate_contacts(
    model,
    antigen_id,
    antibody_ids,
    cutoff
):

    antigen_coords, antigen_meta = extract_atoms(
        model[antigen_id]
    )

    antibody_coords = []
    antibody_meta = []

    for chain_id in antibody_ids:

        coords, meta = extract_atoms(
            model[chain_id]
        )

        antibody_coords.extend(coords)
        antibody_meta.extend(meta)

    antibody_coords = np.array(
        antibody_coords,
        dtype=float
    )

    if len(antigen_coords) == 0:
        raise ValueError(
            "항원 원자 좌표가 없습니다."
        )

    if len(antibody_coords) == 0:
        raise ValueError(
            "항체 원자 좌표가 없습니다."
        )

    antigen_tree = cKDTree(
        antigen_coords
    )

    antibody_tree = cKDTree(
        antibody_coords
    )

    neighbors = antigen_tree.query_ball_tree(
        antibody_tree,
        r=cutoff
    )

    residue_pairs = {}

    atom_pair_count = 0
    minimum_distance = float("inf")

    for i, indices in enumerate(neighbors):

        for j in indices:

            distance = np.linalg.norm(
                antigen_coords[i]
                - antibody_coords[j]
            )

            atom_pair_count += 1

            minimum_distance = min(
                minimum_distance,
                distance
            )

            key = (
                antigen_meta[i]["residue"],
                antibody_meta[j]["residue"]
            )

            if key not in residue_pairs:

                residue_pairs[key] = {

                    "최소 거리(Å)": distance,

                    "접촉 원자쌍 수": 1

                }

            else:

                residue_pairs[key][
                    "최소 거리(Å)"
                ] = min(

                    residue_pairs[key][
                        "최소 거리(Å)"
                    ],

                    distance

                )

                residue_pairs[key][
                    "접촉 원자쌍 수"
                ] += 1

    rows = []

    for key, value in residue_pairs.items():

        rows.append({

            "TNF-α 아미노산": key[0],

            "항체 아미노산": key[1],

            "최소 거리(Å)": value[
                "최소 거리(Å)"
            ],

            "접촉 원자쌍 수": value[
                "접촉 원자쌍 수"
            ]

        })

    columns = [

        "TNF-α 아미노산",

        "항체 아미노산",

        "최소 거리(Å)",

        "접촉 원자쌍 수"

    ]

    df = pd.DataFrame(
        rows,
        columns=columns
    )

    if not df.empty:

        df = df.sort_values(
            "최소 거리(Å)"
        ).reset_index(drop=True)

        median_distance = float(
            df["최소 거리(Å)"].median()
        )

        min_distance = float(
            minimum_distance
        )

    else:

        median_distance = None
        min_distance = None

    return {

        "contacts": df,

        "atom_pairs": atom_pair_count,

        "min_distance": min_distance,

        "median_distance": median_distance

    }


# =========================================================
# 7. SASA 표면적 계산
# =========================================================

def calculate_sasa(
    original_model,
    selected_chains,
    n_points=100
):

    model = copy.deepcopy(
        original_model
    )

    for chain in list(model):

        # 지정된 체인만 유지
        if chain.id not in selected_chains:

            model.detach_child(
                chain.id
            )

            continue

        for residue in list(chain):

            # 아미노산만 남김
            if not is_aa(
                residue,
                standard=False
            ):

                chain.detach_child(
                    residue.id
                )

                continue

            for atom in list(residue):

                element = (
                    atom.element or ""
                ).strip().upper()

                if element in ("H", "D"):

                    residue.detach_child(
                        atom.id
                    )

    if not list(model.get_atoms()):

        raise ValueError(
            "표면적을 계산할 원자가 없습니다."
        )

    sr = ShrakeRupley(
        n_points=n_points
    )

    sr.compute(
        model,
        level="A"
    )

    total_area = sum(

        float(atom.sasa)

        for atom in model.get_atoms()

    )

    return total_area


# =========================================================
# 8. 단백질 복합체 전체 분석
# =========================================================

@st.cache_data(show_spinner=False)
def analyze_complex(
    pdb_text,
    antigen_id,
    antibody_ids,
    cutoff,
    surface_points
):

    model = parse_structure(
        pdb_text
    )

    available_chains = get_chain_ids(
        model
    )

    selected_chains = (
        [antigen_id]
        + list(antibody_ids)
    )

    for chain_id in selected_chains:

        if chain_id not in available_chains:

            raise ValueError(
                f"체인 {chain_id}을 찾을 수 없습니다."
            )

    if antigen_id in antibody_ids:

        raise ValueError(
            "항원과 항체에 같은 체인을 지정할 수 없습니다."
        )

    # 거리 계산
    distance_result = calculate_contacts(

        model,

        antigen_id,

        antibody_ids,

        cutoff

    )

    # 결합 전 항원 SASA
    antigen_sasa = calculate_sasa(

        model,

        [antigen_id],

        surface_points

    )

    # 결합 전 항체 SASA
    antibody_sasa = calculate_sasa(

        model,

        antibody_ids,

        surface_points

    )

    # 결합 후 복합체 SASA
    complex_sasa = calculate_sasa(

        model,

        selected_chains,

        surface_points

    )

    # 가려진 전체 표면적
    bsa = (

        antigen_sasa
        + antibody_sasa
        - complex_sasa

    )

    # 계면 한쪽 기준 면적
    interface_area = bsa / 2

    sequences = {}

    for chain_id in selected_chains:

        sequences[chain_id] = extract_sequence(
            model[chain_id]
        )

    return {

        **distance_result,

        "antigen_sasa": antigen_sasa,

        "antibody_sasa": antibody_sasa,

        "complex_sasa": complex_sasa,

        "bsa": bsa,

        "interface_area": interface_area,

        "sequences": sequences,

        "cutoff": cutoff

    }


# =========================================================
# 9. 3차원 단백질 구조 시각화
# =========================================================

def make_3d_figure(
    pdb_text,
    chain_colors,
    figure_title
):

    model = parse_structure(
        pdb_text
    )

    fig = go.Figure()

    for chain_id, color in chain_colors.items():

        if chain_id not in model:
            continue

        x_values = []
        y_values = []
        z_values = []

        labels = []

        for residue in model[chain_id]:

            if not is_aa(
                residue,
                standard=False
            ):
                continue

            if "CA" not in residue:
                continue

            coord = residue["CA"].coord

            x_values.append(
                float(coord[0])
            )

            y_values.append(
                float(coord[1])
            )

            z_values.append(
                float(coord[2])
            )

            labels.append(
                f"{residue.resname} "
                f"{residue.id[1]}"
            )

        fig.add_trace(

            go.Scatter3d(

                x=x_values,

                y=y_values,

                z=z_values,

                mode="lines+markers",

                name=f"Chain {chain_id}",

                text=labels,

                hovertemplate=(
                    f"Chain {chain_id}"
                    "<br>%{text}"
                    "<extra></extra>"
                ),

                line=dict(
                    color=color,
                    width=5
                ),

                marker=dict(
                    size=2,
                    color=color
                )

            )

        )

    fig.update_layout(

        title=figure_title,

        height=520,

        scene=dict(

            xaxis_title="X (Å)",

            yaxis_title="Y (Å)",

            zaxis_title="Z (Å)",

            aspectmode="data"

        ),

        margin=dict(
            l=0,
            r=0,
            b=0,
            t=50
        )

    )

    return fig


# =========================================================
# 10. 분석 결과 출력 함수
# =========================================================

def display_result(result, chart_key):

    df = result["contacts"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "접촉 원자쌍",
        f"{result['atom_pairs']:,}개"
    )

    col2.metric(
        "접촉 아미노산 쌍",
        f"{len(df):,}쌍"
    )

    col3.metric(
        "결합 계면 면적",
        f"{result['interface_area']:.1f} Å²"
    )

    minimum = result["min_distance"]

    col4.metric(

        "최소 원자 간 거리",

        (
            f"{minimum:.2f} Å"
            if minimum is not None
            else "없음"
        )

    )

    st.markdown(
        "### 접촉 아미노산 목록"
    )

    if df.empty:

        st.warning(
            "현재 거리 기준에서 접촉하는 "
            "아미노산 쌍이 없습니다."
        )

    else:

        st.dataframe(
            df.head(100),
            use_container_width=True,
            hide_index=True
        )

        # 고유한 차트 ID 사용
        fig = px.histogram(

            df,

            x="최소 거리(Å)",

            nbins=20,

            title="접촉 아미노산 쌍의 최소 거리 분포",

            labels={
                "최소 거리(Å)": "최소 거리 (Å)"
            }

        )

        st.plotly_chart(

            fig,

            use_container_width=True,

            key=f"{chart_key}_distance_histogram"

        )

        st.download_button(

            label="접촉 아미노산 데이터 CSV 저장",

            data=df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name=f"{chart_key}_contacts.csv",

            mime="text/csv",

            key=f"{chart_key}_csv_download"

        )

    st.markdown(
        "### 표면적 분석"
    )

    area_df = pd.DataFrame({

        "분석 대상": [

            "TNF-α 단독",

            "항체 단독",

            "결합 복합체"

        ],

        "SASA (Å²)": [

            result["antigen_sasa"],

            result["antibody_sasa"],

            result["complex_sasa"]

        ]

    })

    st.dataframe(
        area_df,
        use_container_width=True,
        hide_index=True
    )

    st.success(

        f"가려진 전체 표면적(BSA): "
        f"{result['bsa']:.2f} Å²\n\n"

        f"계면 한쪽 기준 면적: "
        f"{result['interface_area']:.2f} Å²"

    )

    st.caption(
        "SASA는 용매에 접근할 수 있는 원자 표면을 "
        "수치적으로 근사한 값입니다."
    )


# =========================================================
# 11. 입력값 검증
# =========================================================

def validate_chain_selection(
    antigen_id,
    heavy_id,
    light_id
):

    if antigen_id == heavy_id:

        raise ValueError(
            "TNF-α와 중쇄에 같은 체인을 선택했습니다."
        )

    if antigen_id == light_id:

        raise ValueError(
            "TNF-α와 경쇄에 같은 체인을 선택했습니다."
        )

    if heavy_id == light_id:

        raise ValueError(
            "중쇄와 경쇄에 같은 체인을 선택했습니다."
        )


# =========================================================
# 12. 메인 타이틀
# =========================================================

st.markdown(
    '<div class="main-title">'
    '🧬 Virtual Antibody Design & Evaluation'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'TNF-α 항체 후보의 구조적 적합성을 '
    '수학적으로 분석하는 프로그램'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# =========================================================
# 13. 사이드바 분석 설정
# =========================================================

st.sidebar.title(
    "⚙️ 분석 설정"
)

cutoff = st.sidebar.slider(

    "접촉 판정 거리 (Å)",

    min_value=2.0,

    max_value=10.0,

    value=5.0,

    step=0.5,

    key="global_cutoff"

)

surface_points = st.sidebar.slider(

    "표면 계산 점 개수",

    min_value=50,

    max_value=300,

    value=100,

    step=50,

    key="global_surface_points"

)

st.sidebar.caption(
    "표면 계산 점이 많을수록 근사가 세밀해질 수 있지만 "
    "계산 시간도 길어집니다."
)

st.sidebar.markdown("---")

st.sidebar.write(
    "**기준 항체: Infliximab**"
)

st.sidebar.write(
    "**기준 PDB: 4G3Y**"
)

st.sidebar.write(
    "TNF-α: Chain C"
)

st.sidebar.write(
    "중쇄: Chain H"
)

st.sidebar.write(
    "경쇄: Chain L"
)


# =========================================================
# 14. 기준 항체 자동 분석
# =========================================================

try:

    with st.spinner(
        "기준 항체의 구조를 분석하고 있습니다..."
    ):

        reference_text = download_reference()

        reference_result = analyze_complex(

            reference_text,

            REFERENCE_ANTIGEN,

            [
                REFERENCE_HEAVY,
                REFERENCE_LIGHT
            ],

            cutoff,

            surface_points

        )

except Exception as error:

    st.error(
        f"기준 항체 분석 오류: {error}"
    )

    st.stop()


# =========================================================
# 15. 탭 구성
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs([

    "① 기준 항체 분석",

    "② 가상 항체 후보 등록",

    "③ 구조 비교 평가",

    "④ 수학적 분석"

])


# =========================================================
# TAB 1. 기준 항체 분석
# =========================================================

with tab1:

    st.subheader(
        "기준 항체: Infliximab"
    )

    st.write(
        "실제 TNF-α와 인플릭시맙 Fab의 "
        "결합 구조를 기준 데이터로 사용합니다."
    )

    st.markdown(
        "[RCSB PDB 4G3Y 구조 확인]"
        "(https://www.rcsb.org/structure/4G3Y)"
    )

    st.markdown(
        "### 체인 구성"
    )

    chain_df = pd.DataFrame({

        "체인": [
            "H",
            "L",
            "C"
        ],

        "구성": [
            "항체 중쇄",
            "항체 경쇄",
            "TNF-α"
        ],

        "역할": [
            "항원 결합에 참여",
            "항원 결합에 참여",
            "항원"
        ]

    })

    st.dataframe(
        chain_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        "### 기준 항체의 3차원 구조"
    )

    fig = make_3d_figure(

        reference_text,

        {
            "C": "#38BDF8",
            "H": "#F59E0B",
            "L": "#10B981"
        },

        "Infliximab - TNF-α"

    )

    st.plotly_chart(

        fig,

        use_container_width=True,

        key="reference_structure_3d"

    )

    st.markdown(
        "### 기준 항체 분석 결과"
    )

    display_result(
        reference_result,
        "reference"
    )

    with st.expander(
        "기준 항체의 아미노산 서열 확인"
    ):

        st.write(
            "중쇄 H"
        )

        st.code(
            reference_result["sequences"]["H"]
        )

        st.write(
            "경쇄 L"
        )

        st.code(
            reference_result["sequences"]["L"]
        )


# =========================================================
# TAB 2. 가상 항체 후보 등록
# =========================================================

with tab2:

    st.subheader(
        "가상 항체 후보 설계 및 등록"
    )

    st.write(
        "가상 항체의 서열과 TNF-α 복합체 PDB 구조를 "
        "등록하여 구조적 특징을 평가합니다."
    )

    candidate_name = st.text_input(

        "가상 항체 후보 이름",

        value="Candidate 01",

        key="candidate_name_input"

    )

    st.markdown(
        "## ① 가상 항체 서열 입력"
    )

    candidate_heavy_sequence = st.text_area(

        "가상 항체 중쇄 서열",

        placeholder=(
            "아미노산 1문자 코드를 입력하세요. "
            "예: EVQLVESGG..."
        ),

        height=100,

        key="candidate_heavy_sequence_input"

    )

    candidate_light_sequence = st.text_area(

        "가상 항체 경쇄 서열",

        placeholder=(
            "아미노산 1문자 코드를 입력하세요. "
            "예: DILLTQSP..."
        ),

        height=100,

        key="candidate_light_sequence_input"

    )

    st.caption(
        "가능하면 PDB 구조에 포함된 중쇄·경쇄와 "
        "동일한 서열 범위를 입력하세요. "
        "서열만으로 3차원 구조가 자동 생성되지는 않습니다."
    )

    st.divider()

    st.markdown(
        "## ② 가상 항체의 복합체 구조 업로드"
    )

    candidate_file = st.file_uploader(

        "후보 항체와 TNF-α가 함께 들어 있는 PDB 파일",

        type=["pdb", "ent"],

        key="candidate_pdb_upload",

        help=(
            "TNF-α, 항체 중쇄, 항체 경쇄의 "
            "원자 좌표가 함께 포함된 PDB 파일을 사용하세요."
        )

    )

    if candidate_file is not None:

        candidate_text = candidate_file.getvalue().decode(
            "utf-8",
            errors="replace"
        )

        try:

            candidate_model = parse_structure(
                candidate_text
            )

            candidate_chains = get_chain_ids(
                candidate_model
            )

            st.success(
                f"PDB 파일을 읽었습니다. "
                f"확인된 체인: {candidate_chains}"
            )

            st.markdown(
                "## ③ 체인 지정"
            )

            st.caption(
                "체인 ID는 업로드한 PDB 파일에 표시된 "
                "실제 ID를 기준으로 선택하세요."
            )

            antigen_default = (

                candidate_chains.index("C")

                if "C" in candidate_chains

                else 0

            )

            candidate_antigen = st.selectbox(

                "TNF-α 체인",

                candidate_chains,

                index=antigen_default,

                key="candidate_antigen_select"

            )

            antibody_choices = [

                chain

                for chain in candidate_chains

                if chain != candidate_antigen

            ]

            if len(antibody_choices) < 2:

                st.error(
                    "중쇄와 경쇄를 선택하려면 "
                    "항체 체인이 두 개 이상 필요합니다."
                )

            else:

                heavy_default = (

                    antibody_choices.index("H")

                    if "H" in antibody_choices

                    else 0

                )

                candidate_heavy = st.selectbox(

                    "항체 중쇄",

                    antibody_choices,

                    index=heavy_default,

                    key="candidate_heavy_select"

                )

                light_choices = [

                    chain

                    for chain in antibody_choices

                    if chain != candidate_heavy

                ]

                light_default = (

                    light_choices.index("L")

                    if "L" in light_choices

                    else 0

                )

                candidate_light = st.selectbox(

                    "항체 경쇄",

                    light_choices,

                    index=light_default,

                    key="candidate_light_select"

                )

                st.markdown(
                    "## ④ 후보 구조 분석"
                )

                if st.button(

                    "가상 항체 구조 평가하기",

                    type="primary",

                    key="evaluate_candidate_button"

                ):

                    try:

                        validate_chain_selection(

                            candidate_antigen,

                            candidate_heavy,

                            candidate_light

                        )

                        clean_heavy = clean_sequence(
                            candidate_heavy_sequence
                        )

                        clean_light = clean_sequence(
                            candidate_light_sequence
                        )

                        if not clean_heavy or not clean_light:

                            raise ValueError(
                                "중쇄와 경쇄의 아미노산 서열을 "
                                "모두 입력하세요."
                            )

                        with st.spinner(
                            "가상 항체의 구조를 분석하고 있습니다..."
                        ):

                            candidate_result = analyze_complex(

                                candidate_text,

                                candidate_antigen,

                                [
                                    candidate_heavy,
                                    candidate_light
                                ],

                                cutoff,

                                surface_points

                            )

                        st.session_state[
                            "candidate_result"
                        ] = {

                            "name": candidate_name,

                            "result": candidate_result,

                            "pdb_text": candidate_text,

                            "antigen": candidate_antigen,

                            "heavy": candidate_heavy,

                            "light": candidate_light,

                            "heavy_input": clean_heavy,

                            "light_input": clean_light

                        }

                        st.success(
                            "가상 항체 분석이 완료되었습니다."
                        )

                    except Exception as error:

                        st.error(
                            f"분석 실패: {error}"
                        )

    else:

        st.info(
            "후보 구조의 PDB 파일을 업로드하면 "
            "구조 평가를 진행할 수 있습니다."
        )

    # -----------------------------------------------------
    # 등록된 후보의 분석 결과
    # -----------------------------------------------------

    if "candidate_result" in st.session_state:

        saved = st.session_state[
            "candidate_result"
        ]

        st.divider()

        st.markdown(
            f"### 등록된 후보: {saved['name']}"
        )

        candidate_result = saved["result"]

        st.markdown(
            "#### 서열 일치도 확인"
        )

        structure_heavy = (
            candidate_result["sequences"][
                saved["heavy"]
            ]
        )

        structure_light = (
            candidate_result["sequences"][
                saved["light"]
            ]
        )

        heavy_identity = compare_sequences(

            saved["heavy_input"],

            structure_heavy

        )

        light_identity = compare_sequences(

            saved["light_input"],

            structure_light

        )

        c1, c2 = st.columns(2)

        if heavy_identity:

            c1.metric(

                "중쇄 서열 일치도",

                f"{heavy_identity[0]:.1f}%"

            )

            c1.caption(
                f"정렬 범위 피복률: "
                f"{heavy_identity[1]:.1f}%"
            )

        else:

            c1.warning(
                "중쇄 서열 비교가 불가능합니다."
            )

        if light_identity:

            c2.metric(

                "경쇄 서열 일치도",

                f"{light_identity[0]:.1f}%"

            )

            c2.caption(
                f"정렬 범위 피복률: "
                f"{light_identity[1]:.1f}%"
            )

        else:

            c2.warning(
                "경쇄 서열 비교가 불가능합니다."
            )

        st.caption(
            "서열 일치도는 입력한 서열과 PDB 구조의 "
            "서열이 일치하는지 확인하는 지표입니다."
        )

        st.markdown(
            "#### 후보의 3차원 구조"
        )

        candidate_colors = {

            saved["antigen"]: "#38BDF8",

            saved["heavy"]: "#F59E0B",

            saved["light"]: "#10B981"

        }

        fig = make_3d_figure(

            saved["pdb_text"],

            candidate_colors,

            saved["name"]

        )

        st.plotly_chart(

            fig,

            use_container_width=True,

            key="candidate_structure_3d"

        )

        st.markdown(
            "#### 후보의 구조 분석 결과"
        )

        display_result(
            candidate_result,
            "candidate"
        )


# =========================================================
# TAB 3. 기준 항체와 가상 후보 비교
# =========================================================

with tab3:

    st.subheader(
        "기준 항체와 가상 항체의 구조 비교"
    )

    if "candidate_result" not in st.session_state:

        st.warning(
            "먼저 ② 가상 항체 후보 등록 메뉴에서 "
            "후보 구조를 분석하세요."
        )

    else:

        saved = st.session_state[
            "candidate_result"
        ]

        candidate_result = saved["result"]

        reference_df = reference_result["contacts"]

        candidate_df = candidate_result["contacts"]

        st.markdown(
            f"### Infliximab vs {saved['name']}"
        )

        st.caption(
            "기준 항체와 후보 항체에 동일한 "
            "접촉 거리 기준과 표면 계산 설정을 적용합니다."
        )

        # 비교 표 작성

        comparison_rows = [

            [

                "접촉 원자쌍 수",

                reference_result["atom_pairs"],

                candidate_result["atom_pairs"]

            ],

            [

                "접촉 아미노산 쌍 수",

                len(reference_df),

                len(candidate_df)

            ],

            [

                "TNF-α SASA (Å²)",

                reference_result["antigen_sasa"],

                candidate_result["antigen_sasa"]

            ],

            [

                "항체 SASA (Å²)",

                reference_result["antibody_sasa"],

                candidate_result["antibody_sasa"]

            ],

            [

                "결합 계면 면적 (Å²)",

                reference_result["interface_area"],

                candidate_result["interface_area"]

            ],

            [

                "최소 원자 간 거리 (Å)",

                reference_result["min_distance"],

                candidate_result["min_distance"]

            ]

        ]

        comparison_df = pd.DataFrame(

            comparison_rows,

            columns=[

                "평가 지표",

                "기준 항체",

                "가상 항체"

            ]

        )

        st.dataframe(

            comparison_df,

            use_container_width=True,

            hide_index=True

        )

        st.markdown(
            "### 결합 계면 면적 비교"
        )

        area_fig = go.Figure()

        area_fig.add_trace(

            go.Bar(

                x=[
                    "기준 항체",
                    "가상 항체"
                ],

                y=[

                    reference_result["interface_area"],

                    candidate_result["interface_area"]

                ],

                text=[

                    f"{reference_result['interface_area']:.1f}",

                    f"{candidate_result['interface_area']:.1f}"

                ],

                textposition="auto",

                name="결합 계면 면적"

            )

        )

        area_fig.update_layout(

            title="항체별 결합 계면 면적",

            yaxis_title="면적 (Å²)",

            height=400

        )

        st.plotly_chart(

            area_fig,

            use_container_width=True,

            key="comparison_area_chart"

        )

        st.markdown(
            "### 접촉 거리 분포 비교"
        )

        distance_fig = go.Figure()

        if not reference_df.empty:

            distance_fig.add_trace(

                go.Histogram(

                    x=reference_df["최소 거리(Å)"],

                    name="기준 항체",

                    opacity=0.65

                )

            )

        if not candidate_df.empty:

            distance_fig.add_trace(

                go.Histogram(

                    x=candidate_df["최소 거리(Å)"],

                    name="가상 항체",

                    opacity=0.65

                )

            )

        distance_fig.update_layout(

            barmode="overlay",

            title="접촉 아미노산 쌍의 최소 거리 분포",

            xaxis_title="거리 (Å)",

            yaxis_title="아미노산 쌍 수",

            height=400

        )

        st.plotly_chart(

            distance_fig,

            use_container_width=True,

            key="comparison_distance_chart"

        )

        st.info(
            "접촉 수와 계면 면적은 구조적 비교 지표입니다. "
            "이 값만으로 실제 결합 친화도나 치료 효과를 "
            "판정할 수는 없습니다."
        )


# =========================================================
# TAB 4. 수학적 분석
# =========================================================

with tab4:

    st.subheader(
        "미적분을 활용한 수학적 구조 분석"
    )

    st.write(
        "실제 단백질 구조에서 계산한 결과와 "
        "고등학교 미적분 개념을 연결합니다."
    )

    # -----------------------------------------------------
    # ① 정적분
    # -----------------------------------------------------

    st.divider()

    st.markdown(
        "## ① 정적분을 이용한 단면 넓이 분석"
    )

    st.write(
        "실제 단백질의 SASA는 원자 표면을 작은 점으로 "
        "나누어 노출된 면적을 합산하여 근사합니다. "
        "이는 정적분의 누적 원리와 연결됩니다."
    )

    st.latex(
        r"A \approx \sum_{i=1}^{n}\Delta A_i"
    )

    st.warning(
        "아래 계산은 실제 단백질 계면 면적이 아니라 "
        "정적분의 원리를 설명하기 위한 2차원 가상 모형입니다."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        L = st.slider(

            "단면 길이 L",

            2.0,

            12.0,

            8.0,

            0.5,

            key="integral_length"

        )

    with c2:

        h = st.slider(

            "단면의 최대 높이 h",

            0.5,

            5.0,

            2.0,

            0.1,

            key="integral_height"

        )

    with c3:

        remaining = st.slider(

            "결합 후 남은 넓이 비율",

            0.1,

            1.0,

            0.6,

            0.05,

            key="integral_remaining"

        )

    x = np.linspace(
        0,
        L,
        501
    )

    y_before = (
        4 * h * x * (L - x) / L**2
    )

    y_after = (
        remaining * y_before
    )

    dx = np.diff(x)

    # 사다리꼴 공식으로 정적분 근사

    area_before = np.sum(

        (
            y_before[:-1]
            + y_before[1:]
        )
        / 2
        * dx

    )

    area_after = np.sum(

        (
            y_after[:-1]
            + y_after[1:]
        )
        / 2
        * dx

    )

    integral_fig = go.Figure()

    integral_fig.add_trace(

        go.Scatter(

            x=x,

            y=y_before,

            mode="lines",

            fill="tozeroy",

            name="결합 전"

        )

    )

    integral_fig.add_trace(

        go.Scatter(

            x=x,

            y=y_after,

            mode="lines",

            fill="tozeroy",

            name="결합 후 가상 모형"

        )

    )

    integral_fig.update_layout(

        title="정적분을 이용한 단면 넓이 근사",

        xaxis_title="위치 x",

        yaxis_title="높이 f(x)",

        height=400

    )

    st.plotly_chart(

        integral_fig,

        use_container_width=True,

        key="integral_area_chart"

    )

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "결합 전 넓이",

        f"{area_before:.3f}"

    )

    c2.metric(

        "결합 후 넓이",

        f"{area_after:.3f}"

    )

    c3.metric(

        "감소한 넓이",

        f"{area_before - area_after:.3f}"

    )

    st.latex(

        r"A=\int_0^L"
        r"\frac{4hx(L-x)}{L^2}\,dx"
        r"=\frac{2hL}{3}"

    )

    st.caption(
        "결합 후 남은 넓이 비율은 사용자가 정한 가정값입니다."
    )

    # -----------------------------------------------------
    # ② 미분
    # -----------------------------------------------------

    st.divider()

    st.markdown(
        "## ② 미분을 이용한 거리 차이 분석"
    )

    st.write(
        "기준 항체와 가상 항체의 접촉 아미노산 쌍에 대한 "
        "최소 거리 중앙값을 비교합니다."
    )

    st.info(
        "이 함수는 실제 분자 결합 에너지가 아니라 "
        "기준 항체의 거리 중앙값과 비교 대상의 거리 차이를 "
        "표현하는 수학적 함수입니다."
    )

    st.latex(
        r"D(x)=(x-d_0)^2"
    )

    st.latex(
        r"D'(x)=2(x-d_0)"
    )

    reference_median = (
        reference_result["median_distance"]
    )

    candidate_median = None

    if "candidate_result" in st.session_state:

        candidate_median = (
            st.session_state[
                "candidate_result"
            ]["result"]["median_distance"]
        )

    if (
        reference_median is None
        or candidate_median is None
    ):

        st.warning(
            "기준 항체와 가상 항체 모두 "
            "접촉 아미노산 쌍이 있어야 분석할 수 있습니다."
        )

    else:

        c1, c2 = st.columns(2)

        c1.metric(

            "기준 항체 거리 중앙값",

            f"{reference_median:.3f} Å"

        )

        c2.metric(

            "가상 항체 거리 중앙값",

            f"{candidate_median:.3f} Å"

        )

        x_min = max(

            0,

            min(
                reference_median,
                candidate_median
            ) - 2

        )

        x_max = (

            max(
                reference_median,
                candidate_median
            ) + 2

        )

        xx = np.linspace(
            x_min,
            x_max,
            400
        )

        D = (
            xx - reference_median
        )**2

        D_candidate = (
            candidate_median - reference_median
        )**2

        derivative_candidate = (
            2 * (
                candidate_median
                - reference_median
            )
        )

        derivative_fig = go.Figure()

        derivative_fig.add_trace(

            go.Scatter(

                x=xx,

                y=D,

                mode="lines",

                name="D(x)"

            )

        )

        derivative_fig.add_trace(

            go.Scatter(

                x=[candidate_median],

                y=[D_candidate],

                mode="markers",

                marker=dict(
                    size=12,
                    color="#F59E0B"
                ),

                name="가상 항체 위치"

            )

        )

        derivative_fig.add_vline(

            x=reference_median,

            line_dash="dash",

            annotation_text="기준 항체 거리"

        )

        derivative_fig.update_layout(

            title="기준 항체와 후보의 거리 차이 함수",

            xaxis_title="거리 x (Å)",

            yaxis_title="거리 차이의 제곱",

            height=400

        )

        st.plotly_chart(

            derivative_fig,

            use_container_width=True,

            key="derivative_distance_chart"

        )

        c1, c2 = st.columns(2)

        c1.metric(

            "거리 차이 함수값",

            f"{D_candidate:.4f}"

        )

        c2.metric(

            "도함수 값",

            f"{derivative_candidate:.4f}"

        )

        if derivative_candidate > 0:

            st.write(
                "가상 항체의 거리 중앙값이 "
                "기준 항체보다 큰 쪽에 있습니다."
            )

        elif derivative_candidate < 0:

            st.write(
                "가상 항체의 거리 중앙값이 "
                "기준 항체보다 작은 쪽에 있습니다."
            )

        else:

            st.success(
                "두 항체의 거리 중앙값이 같습니다."
            )

        st.caption(
            "도함수는 기준 거리에서 벗어나는 방향을 나타냅니다. "
            "이를 실제 결합 안정성으로 해석해서는 안 됩니다."
        )


# =========================================================
# 16. 연구 해석 시 주의사항
# =========================================================

st.divider()

st.markdown(
    "## 연구 해석 시 주의사항"
)

st.write(
    "본 프로그램은 실제 단백질 구조 데이터에서 "
    "원자 간 거리와 용매 접근 가능 표면적을 계산하고, "
    "가상 항체 후보의 구조적 특성을 기준 항체와 "
    "비교하는 교육용 분석 프로그램입니다."
)

st.write(
    "가상 항체의 3차원 구조는 별도의 구조 예측 과정을 "
    "통해 준비해야 합니다. 서열 입력만으로 구조가 "
    "자동 생성되지는 않습니다."
)

st.write(
    "접촉 원자 수나 표면적만으로 실제 결합 친화도와 "
    "치료 효과를 확정할 수 없습니다. "
    "실제 결합 친화도 검증에는 별도의 물리화학적 "
    "분석과 실험적 검증이 필요합니다."
)

st.caption(
    "Virtual Antibody Design & Evaluation | "
    "Python · Streamlit · Biopython · NumPy · SciPy · Plotly"
)
