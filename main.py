
import io
import math

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go

from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa


# ============================================================
# 1. 기본 설정
# ============================================================

st.set_page_config(
    page_title="TNF-alpha & Infliximab Analyzer",
    page_icon="🧬",
    layout="wide"
)

PDB_ID = "4G3Y"
PDB_URL = "https://files.rcsb.org/download/4g3y.cif"

# 실제 SPR 연구 IFX_REF 5회 측정값의 산술평균
# Table S7
REFERENCE_KON = 3.04e6
REFERENCE_KOFF = 1.788e-4

REFERENCE_KD = (
    REFERENCE_KOFF / REFERENCE_KON
)

AA_MAP = {
    "ALA": "A", "ARG": "R", "ASN": "N",
    "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H",
    "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M"
}

CHAIN_ROLES = {
    "A": "Infliximab Fab Light chain",
    "B": "Infliximab Fab Heavy chain",
    "C": "TNF-alpha"
}


# ============================================================
# 2. 디자인
# ============================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(
            ellipse at 5% 5%,
            rgba(151,214,240,0.36),
            transparent 37%
        ),
        radial-gradient(
            ellipse at 95% 12%,
            rgba(206,187,240,0.30),
            transparent 35%
        ),
        linear-gradient(
            135deg,
            #eff7ff,
            #f8f8ff 50%,
            #edf6fc
        );
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #e7f0fa,
        #f0f1fa
    );
    border-right: 1px solid #d4e2f0;
}

[data-testid="stSidebar"] * {
    color: #29425f;
}

h1,h2,h3,h4,p,label {
    color: #263e5b !important;
}

.hero {
    padding: 32px;
    border: 1px solid #d8e6f5;
    border-radius: 22px;
    background:
        radial-gradient(
            ellipse at 88% 15%,
            rgba(193,177,238,0.34),
            transparent 45%
        ),
        linear-gradient(
            120deg,
            #ffffff,
            #edf6ff
        );
    box-shadow: 0 12px 38px rgba(80,115,160,0.11);
    margin-bottom: 24px;
}

.hero-tag {
    color: #398bac;
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero h1 {
    color: #203f63 !important;
    font-size: 2.2rem;
    font-weight: 850;
    margin: 12px 0;
}

.hero p {
    color: #5c7390 !important;
    line-height: 1.8;
}

.section-card {
    padding: 16px 20px;
    border-left: 4px solid #47adc2;
    border-radius: 5px 13px 13px 5px;
    background: linear-gradient(
        90deg,
        rgba(93,180,204,0.14),
        rgba(153,142,210,0.06)
    );
    margin: 23px 0 17px;
}

.section-card h3 {
    color: #294967 !important;
    margin: 0;
    font-size: 1.15rem;
}

.section-card p {
    color: #6c829b !important;
    margin: 5px 0 0;
    font-size: 0.8rem;
}

.step-card {
    padding: 19px;
    min-height: 112px;
    background: rgba(255,255,255,0.91);
    border: 1px solid #dce8f4;
    border-radius: 15px;
    box-shadow: 0 5px 20px rgba(80,115,160,0.08);
}

.step-num {
    color: #388da9;
    font-size: 0.76rem;
    font-weight: 800;
    letter-spacing: 2px;
}

.step-title {
    color: #294765;
    font-size: 1rem;
    font-weight: 800;
    margin-top: 9px;
}

.step-desc {
    color: #6a7f98;
    font-size: 0.8rem;
    margin-top: 6px;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.93);
    border: 1px solid #d7e5f2;
    border-radius: 15px;
    padding: 17px;
    box-shadow: 0 4px 16px rgba(75,110,150,0.07);
}

[data-testid="stMetricLabel"] {
    color: #607b97 !important;
}

[data-testid="stMetricValue"] {
    color: #285276 !important;
}

.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
    color: white !important;
    background: linear-gradient(
        110deg,
        #438eae,
        #8071b6
    ) !important;
    border: 1px solid rgba(255,255,255,0.6) !important;
    border-radius: 10px !important;
    min-height: 42px;
    font-weight: 700;
}

.stTextInput input,
.stNumberInput input {
    background: white !important;
    color: #263e5b !important;
    border: 1px solid #cbdcec !important;
    border-radius: 10px !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 7px;
    background: rgba(223,237,249,0.75);
    padding: 8px;
    border: 1px solid #d7e6f3;
    border-radius: 13px;
}

.stTabs [data-baseweb="tab"] {
    color: #476681;
    background: rgba(255,255,255,0.7);
    border-radius: 9px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(
        120deg,
        #6bb2c9,
        #9385c5
    ) !important;
    color: white !important;
}

[data-testid="stExpander"] {
    background: rgba(255,255,255,0.88);
    border: 1px solid #d9e7f3;
    border-radius: 12px;
}

hr {
    border-color: #dbe6f1;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. 화면 구성 함수
# ============================================================

def section_heading(number, title, description=""):

    st.markdown(
        f"""
        <div class="section-card">
            <h3>{number} · {title}</h3>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def step_card(number, title, description):

    st.markdown(
        f"""
        <div class="step-card">
            <div class="step-num">{number}</div>
            <div class="step-title">{title}</div>
            <div class="step-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 4. 실제 결합 동역학 계산
# ============================================================

def calculate_binding(
    antibody_nM,
    antigen_nM,
    duration_min,
    kon=REFERENCE_KON,
    koff=REFERENCE_KOFF,
    points=1201
):

    if antibody_nM <= 0 or antigen_nM <= 0:

        raise ValueError(
            "항체와 항원 농도는 0보다 커야 합니다."
        )

    if duration_min <= 0:

        raise ValueError(
            "관찰 시간은 0보다 커야 합니다."
        )

    if kon <= 0 or koff <= 0:

        raise ValueError(
            "결합 속도와 해리 속도 상수는 양수여야 합니다."
        )

    # nM -> M
    antibody_M = antibody_nM * 1e-9

    antigen_M = antigen_nM * 1e-9

    # 평형 해리 상수
    kd = koff / kon

    kd_nM = kd * 1e9

    # 관측 가능한 유효 결합 속도
    kobs = (
        kon * antibody_M + koff
    )

    # 평형 결합 비율
    theta_eq = (
        antibody_M / (antibody_M + kd)
    )

    # 시간 축 (분)
    time_min = np.linspace(
        0,
        duration_min,
        points
    )

    # 계산용 시간 (초)
    time_sec = time_min * 60.0

    # 시간별 항원-항체 결합 비율
    theta = (

        theta_eq
        * (
            1 - np.exp(
                -kobs * time_sec
            )
        )

    )

    # 복합체 농도 (nM)
    complex_nM = (
        antigen_nM * theta
    )

    # 미분: nM/s -> nM/min
    derivative = (

        antigen_nM
        * theta_eq
        * kobs
        * np.exp(-kobs * time_sec)

        * 60

    )

    # 평형 결합량의 50, 90, 99% 도달 시간
    t50 = (
        -math.log(0.5) / kobs / 60
    )

    t90 = (
        -math.log(0.1) / kobs / 60
    )

    t99 = (
        -math.log(0.01) / kobs / 60
    )

    # 항체가 없는 조건에서의 해리 반감기
    off_half = (
        math.log(2) / koff / 60
    )

    # 정적분: 해석적 계산
    total_sec = duration_min * 60

    auc_analytic = (

        antigen_nM
        * theta_eq
        * (
            total_sec
            - (
                1 - np.exp(
                    -kobs * total_sec
                )
            ) / kobs
        )

        / 60

    )

    # 정적분: 사다리꼴 공식
    dt = np.diff(time_min)

    auc_numeric = float(

        np.sum(

            0.5
            * (
                complex_nM[:-1]
                + complex_nM[1:]
            )
            * dt

        )

    )

    return {

        "time": time_min,

        "complex": complex_nM,

        "occupancy": theta * 100,

        "derivative": derivative,

        "kd_M": kd,

        "kd_nM": kd_nM,

        "kobs": kobs,

        "theta_eq": theta_eq,

        "equilibrium_complex": (
            antigen_nM * theta_eq
        ),

        "t50": t50,

        "t90": t90,

        "t99": t99,

        "off_half": off_half,

        "initial_rate": float(
            derivative[0]
        ),

        "auc_analytic": float(
            auc_analytic
        ),

        "auc_numeric": auc_numeric,

        "antibody_nM": antibody_nM,

        "antigen_nM": antigen_nM,

        "kon": kon,

        "koff": koff

    }


# ============================================================
# 5. 실제 4G3Y 구조 다운로드
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def download_4g3y():

    response = requests.get(
        PDB_URL,
        timeout=60
    )

    response.raise_for_status()

    text = response.text

    if "_atom_site." not in text:

        raise ValueError(
            "다운로드한 파일이 올바른 mmCIF 구조 파일이 아닙니다."
        )

    return text


# ============================================================
# 6. PDB 구조 읽기
# ============================================================

def parse_4g3y(text):

    parser = MMCIFParser(
        QUIET=True,
        auth_chains=False
    )

    structure = parser.get_structure(
        "4G3Y",
        io.StringIO(text)
    )

    models = list(
        structure.get_models()
    )

    if not models:

        raise ValueError(
            "구조 파일에서 모델을 찾을 수 없습니다."
        )

    model = models[0]

    required = {"A", "B", "C"}

    available = {
        chain.id
        for chain in model
    }

    if not required.issubset(available):

        raise ValueError(
            "4G3Y의 예상 체인을 찾을 수 없습니다. "
            f"확인된 체인: {available}"
        )

    return model


# ============================================================
# 7. 3차원 체인 좌표 추출
# ============================================================

def extract_chain_coordinates(model):

    result = {}

    for chain_id, role in CHAIN_ROLES.items():

        chain = model[chain_id]

        coords = []
        labels = []

        for residue in chain:

            if not is_aa(
                residue,
                standard=False
            ):

                continue

            if "CA" not in residue:
                continue

            ca = residue["CA"]

            aa = AA_MAP.get(
                residue.resname.upper(),
                "X"
            )

            coords.append(
                np.asarray(
                    ca.coord,
                    dtype=float
                )
            )

            labels.append(
                f"{aa}{residue.id[1]}"
            )

        if not coords:

            raise ValueError(
                f"{role}에서 Cα 좌표를 찾지 못했습니다."
            )

        result[role] = {

            "coords": np.asarray(coords),

            "labels": labels,

            "count": len(coords)

        }

    return result


# ============================================================
# 8. 구조상 근접도 계산
# ============================================================

def calculate_interface(chains):

    fab_coords = np.vstack([

        chains["Infliximab Fab Light chain"]["coords"],

        chains["Infliximab Fab Heavy chain"]["coords"]

    ])

    antigen_coords = (
        chains["TNF-alpha"]["coords"]
    )

    distances = np.linalg.norm(

        fab_coords[:, None, :]
        - antigen_coords[None, :, :],

        axis=2

    )

    return {

        "minimum_distance": float(
            distances.min()
        ),

        "near_pairs": int(
            np.sum(distances < 10.0)
        )

    }


# ============================================================
# 9. 실제 복합체 3차원 구조 그래프
# ============================================================

def make_structure_figure(chains):

    fig = go.Figure()

    colors = {

        "Infliximab Fab Light chain": "#3998bd",

        "Infliximab Fab Heavy chain": "#947ac7",

        "TNF-alpha": "#e5a052"

    }

    for role, data in chains.items():

        xyz = data["coords"]

        fig.add_trace(

            go.Scatter3d(

                x=xyz[:, 0],

                y=xyz[:, 1],

                z=xyz[:, 2],

                mode="lines+markers",

                name=role,

                text=data["labels"],

                hovertemplate=(
                    "%{text}<br>"
                    "X: %{x:.2f} Å<br>"
                    "Y: %{y:.2f} Å<br>"
                    "Z: %{z:.2f} Å"
                    "<extra></extra>"
                ),

                line={

                    "color": colors[role],

                    "width": 5

                },

                marker={

                    "size": 3,

                    "color": colors[role]

                }

            )

        )

    fig.update_layout(

        title="TNF-α와 Infliximab Fab 결합 구조 · 4G3Y",

        height=630,

        template="plotly_white",

        paper_bgcolor="rgba(255,255,255,0.8)",

        plot_bgcolor="#f7faff",

        font={
            "color": "#304a65"
        },

        scene={

            "xaxis_title": "X (Å)",

            "yaxis_title": "Y (Å)",

            "zaxis_title": "Z (Å)",

            "aspectmode": "data",

            "bgcolor": "#f5f9ff"

        }

    )

    return fig


# ============================================================
# 10. 결합량 그래프
# ============================================================

def make_binding_figure(reference, candidate=None):

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=reference["time"],

            y=reference["complex"],

            mode="lines",

            name="실제 인플릭시맙",

            line={

                "color": "#3998bd",

                "width": 3.5

            }

        )

    )

    fig.add_hline(

        y=reference["equilibrium_complex"],

        line_dash="dot",

        line_color="#98aabd",

        annotation_text="기준 항체의 평형 결합량"

    )

    if candidate is not None:

        fig.add_trace(

            go.Scatter(

                x=candidate["time"],

                y=candidate["complex"],

                mode="lines",

                name="가상 후보 항체",

                line={

                    "color": "#9276c7",

                    "width": 3,

                    "dash": "dash"

                }

            )

        )

        fig.add_hline(

            y=candidate["equilibrium_complex"],

            line_dash="dot",

            line_color="#c1a7d7",

            annotation_text="가상 후보 평형 결합량"

        )

    fig.update_layout(

        title="시간에 따른 항원-항체 복합체 형성량",

        xaxis_title="시간 (분)",

        yaxis_title="복합체 농도 (nM)",

        template="plotly_white",

        height=450,

        paper_bgcolor="rgba(255,255,255,0.85)",

        plot_bgcolor="#f8fbff",

        font_color="#304a65",

        legend={

            "orientation": "h",

            "y": 1.13

        }

    )

    return fig


# ============================================================
# 11. 미분 그래프
# ============================================================

def make_derivative_figure(reference, candidate=None):

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=reference["time"],

            y=reference["derivative"],

            mode="lines",

            name="실제 인플릭시맙",

            line={

                "color": "#3998bd",

                "width": 3.5

            }

        )

    )

    if candidate is not None:

        fig.add_trace(

            go.Scatter(

                x=candidate["time"],

                y=candidate["derivative"],

                mode="lines",

                name="가상 후보 항체",

                line={

                    "color": "#9276c7",

                    "width": 3,

                    "dash": "dash"

                }

            )

        )

    fig.update_layout(

        title="시간에 따른 복합체 형성 속도",

        xaxis_title="시간 (분)",

        yaxis_title="결합량의 변화율 (nM/min)",

        template="plotly_white",

        height=430,

        paper_bgcolor="rgba(255,255,255,0.85)",

        plot_bgcolor="#f8fbff",

        font_color="#304a65",

        legend={

            "orientation": "h",

            "y": 1.13

        }

    )

    return fig


# ============================================================
# 12. 메인 제목
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">
        ANTIBODY ENGINEERING · MATHEMATICAL MODELING
    </div>
    <h1>🧬 TNF-α & Infliximab Binding Analyzer</h1>
    <p>
        실제 TNF-α와 인플릭시맙의 결합 구조를 확인하고,
        미분과 적분으로 시간에 따른 항체-항원 결합 특성을 분석합니다.
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 13. 고정된 연구 대상
# ============================================================

section_heading(
    "01",
    "분석 대상",
    "이번 프로그램에서는 항원과 항체를 고정하여 분석합니다."
)

c1, c2 = st.columns(2)

with c1:

    step_card(
        "ANTIGEN",
        "TNF-α",
        "염증 및 면역 반응에 관여하는 사이토카인"
    )

with c2:

    step_card(
        "ANTIBODY",
        "Infliximab",
        "TNF-α를 표적으로 하는 단클론 항체 바이오의약품"
    )

st.markdown(
    """
    <div style="
        padding:15px 18px;
        background:rgba(222,239,250,0.7);
        border:1px solid #cfdfed;
        border-radius:12px;
        margin-top:15px;
        color:#405c79;">
        <b>실제 결합 구조: PDB 4G3Y</b><br>
        X선 결정학으로 확인된 TNF-α와 인플릭시맙 Fab 절편의 복합체입니다.
        전체 항체가 아닌 항원 결합 부위(Fab)가 포함되어 있습니다.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 14. 실제 실험값 표시
# ============================================================

section_heading(
    "02",
    "실제 결합 동역학 실험값",
    "인플릭시맙과 TNF-α의 SPR 측정 반복값 평균을 적용합니다."
)

metric_df = pd.DataFrame({

    "측정 항목": [

        "결합 속도 상수",

        "해리 속도 상수",

        "평형 해리 상수"

    ],

    "기호": [

        "k_on",

        "k_off",

        "K_D"

    ],

    "값": [

        f"{REFERENCE_KON:.3e}",

        f"{REFERENCE_KOFF:.3e}",

        f"{REFERENCE_KD:.3e}"

    ],

    "단위": [

        "M⁻¹s⁻¹",

        "s⁻¹",

        "M"

    ]

})

st.dataframe(

    metric_df,

    use_container_width=True,

    hide_index=True

)

st.markdown(
    """
    **참고 실험 조건:** SPR 기반 1:1 결합 모델, 인간 TNF-α 사용,
    인플릭시맙 IgG 포획, TNF-α 분석물질 농도 0~16 nM.
    결합 관찰 300초, 해리 관찰 600초.
    """
)

st.markdown(
    "[실제 연구의 보충자료 Table S6·S7 확인](https://files.springernature.com/getResource/40259_2025_722_MOESM1_ESM.pdf)"
)

st.caption(
    "프로그램은 다섯 반복 측정값의 평균을 사용합니다. "
    "평균값은 계산 조건과 측정 방법에 따라 달라질 수 있습니다."
)


# ============================================================
# 15. 결합 조건 설정
# ============================================================

section_heading(
    "03",
    "결합 조건 설정",
    "항체와 항원의 농도 및 관찰 시간을 설정합니다."
)

c1, c2, c3 = st.columns(3)

with c1:

    antibody_nM = st.number_input(

        "항체 농도 (nM)",

        min_value=0.001,

        max_value=10000.0,

        value=1.0,

        step=0.1,

        format="%.3f"

    )

with c2:

    antigen_nM = st.number_input(

        "항원 농도 (nM)",

        min_value=0.0001,

        max_value=1000.0,

        value=0.01,

        step=0.001,

        format="%.4f"

    )

with c3:

    duration_min = st.number_input(

        "관찰 시간 (분)",

        min_value=1,

        max_value=240,

        value=60,

        step=1

    )


ratio = antibody_nM / antigen_nM

if ratio >= 100:

    st.success(
        f"항체 농도는 항원 농도의 {ratio:.1f}배입니다. "
        "자유 항체 농도를 거의 일정하게 보는 가정에 적합한 조건입니다."
    )

elif ratio >= 10:

    st.warning(
        "항체가 항원보다 많지만 농도 차이가 충분히 크지 않을 수 있습니다. "
        "자유 항체 농도가 일정하다는 가정으로 계산한 근사값입니다."
    )

else:

    st.warning(
        "항체와 항원의 농도 차이가 작습니다. "
        "이 모델의 자유 항체 농도 일정 가정이 잘 맞지 않을 수 있습니다."
    )


# ============================================================
# 16. 가상 후보 항체 비교
# ============================================================

section_heading(
    "04",
    "가상 항체 후보 비교",
    "실제 인플릭시맙과 결합 속도 및 해리 속도가 다른 가상 조건을 비교합니다."
)

compare_candidate = st.checkbox(

    "가상 후보 항체 비교 기능 사용",

    value=False,

    key="compare_candidate"

)

kon_multiplier = 1.5

koff_multiplier = 0.5

if compare_candidate:

    st.info(
        "가상 후보는 실제로 개발되거나 측정된 항체가 아닙니다. "
        "인플릭시맙의 속도 상수를 임의로 변경하여 "
        "결합 양상이 어떻게 달라지는지 비교하는 수학적 모형입니다."
    )

    c1, c2 = st.columns(2)

    with c1:

        kon_multiplier = st.slider(

            "가상 후보의 결합 속도 배수",

            min_value=0.2,

            max_value=5.0,

            value=1.5,

            step=0.1

        )

    with c2:

        koff_multiplier = st.slider(

            "가상 후보의 해리 속도 배수",

            min_value=0.1,

            max_value=5.0,

            value=0.5,

            step=0.1

        )


# ============================================================
# 17. 기준 항체 계산
# ============================================================

reference = calculate_binding(

    antibody_nM,

    antigen_nM,

    duration_min,

    REFERENCE_KON,

    REFERENCE_KOFF

)


# ============================================================
# 18. 가상 후보 계산
# ============================================================

candidate = None

if compare_candidate:

    candidate = calculate_binding(

        antibody_nM,

        antigen_nM,

        duration_min,

        REFERENCE_KON * kon_multiplier,

        REFERENCE_KOFF * koff_multiplier

    )


# ============================================================
# 19. 결과 탭
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([

    "① 실제 결합 구조",

    "② 시간에 따른 결합량",

    "③ 미분과 적분",

    "④ 결과 해석"

])


# ============================================================
# TAB 1. 3차원 결합 구조
# ============================================================

with tab1:

    section_heading(
        "01",
        "실제 항원-항체 복합체 구조",
        "RCSB PDB의 4G3Y X선 결정 구조를 사용합니다."
    )

    st.write(
        "TNF-α와 인플릭시맙 Fab가 실제로 결합한 구조를 확인합니다. "
        "구조의 각 체인을 구분하여 시각화합니다."
    )

    st.markdown(
        "[RCSB PDB 공식 구조 정보](https://www.rcsb.org/structure/4G3Y)"
    )

    if st.button(

        "실제 3차원 구조 불러오기",

        type="primary",

        key="load_4g3y"

    ):

        try:

            with st.spinner(
                "RCSB PDB에서 구조를 다운로드하는 중..."
            ):

                cif_text = download_4g3y()

                model = parse_4g3y(
                    cif_text
                )

                chains = extract_chain_coordinates(
                    model
                )

                interface = calculate_interface(
                    chains
                )

                st.session_state[
                    "structure_data"
                ] = {

                    "text": cif_text,

                    "chains": chains,

                    "interface": interface

                }

            st.success(
                "실제 결합 구조를 불러왔습니다."
            )

        except Exception as error:

            st.error(
                f"구조 조회 오류: {error}"
            )

    structure_data = st.session_state.get(
        "structure_data"
    )

    if structure_data:

        chains = structure_data["chains"]

        st.markdown("### 실제 복합체의 구성")

        chain_df = pd.DataFrame([

            {

                "체인": "A",

                "구성": "인플릭시맙 Fab 경쇄",

                "아미노산 수": chains[
                    "Infliximab Fab Light chain"
                ]["count"]

            },

            {

                "체인": "B",

                "구성": "인플릭시맙 Fab 중쇄",

                "아미노산 수": chains[
                    "Infliximab Fab Heavy chain"
                ]["count"]

            },

            {

                "체인": "C",

                "구성": "TNF-α",

                "아미노산 수": chains[
                    "TNF-alpha"
                ]["count"]

            }

        ])

        st.dataframe(

            chain_df,

            use_container_width=True,

            hide_index=True

        )

        structure_fig = make_structure_figure(
            chains
        )

        st.plotly_chart(

            structure_fig,

            use_container_width=True,

            key="complex_3d_plot"

        )

        interface = structure_data["interface"]

        c1, c2 = st.columns(2)

        c1.metric(
            "가장 가까운 Cα 원자 거리",
            f"{interface['minimum_distance']:.2f} Å"
        )

        c2.metric(
            "10 Å 이내 Cα 원자 쌍",
            f"{interface['near_pairs']}쌍"
        )

        st.info(
            "위 거리는 구조상 근접도를 확인하는 보조 지표입니다. "
            "원자 전체의 정확한 접촉 분석이나 결합 에너지를 의미하지 않습니다. "
            "표시한 구조는 비대칭 단위의 한 Fab와 TNF-α 사슬을 보여줍니다."
        )

        st.download_button(

            "4G3Y 구조 파일 다운로드",

            data=structure_data["text"],

            file_name="4G3Y_infliximab_TNF_alpha.cif",

            mime="text/plain",

            key="download_4g3y"

        )


# ============================================================
# TAB 2. 시간에 따른 결합량
# ============================================================

with tab2:

    section_heading(
        "02",
        "시간에 따른 항원-항체 결합량",
        "항체 농도와 실제 결합·해리 속도에 따른 복합체 형성량을 계산합니다."
    )

    st.markdown("### 계산에 사용한 수학적 모델")

    st.write(
        "항체 농도가 일정하다고 가정하고, "
        "항원 중 항체와 결합한 비율이 시간에 따라 증가하는 "
        "1:1 가역 결합 모델을 사용합니다."
    )

    st.latex(
        r"Ab+Ag\underset{k_{off}}{\overset{k_{on}}{\rightleftharpoons}}AbAg"
    )

    st.latex(
        r"\theta(t)=\theta_{eq}"
        r"\left(1-e^{-k_{obs}t}\right)"
    )

    st.write(
        "여기서 θ(t)는 전체 항원 중 항체와 결합한 비율입니다. "
        "이를 이용하여 복합체 농도를 계산합니다."
    )

    st.latex(
        r"C(t)=[Ag]_0\theta(t)"
    )

    st.divider()

    st.markdown("### 계산 결과")

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "평형 결합 비율",

        f"{reference['theta_eq'] * 100:.2f}%"

    )

    c2.metric(

        "평형 복합체 농도",

        f"{reference['equilibrium_complex']:.5f} nM"

    )

    c3.metric(

        "평형 결합량의 90% 도달 시간",

        f"{reference['t90']:.2f}분"

    )

    if candidate is not None:

        st.markdown("### 가상 후보와 비교")

        comparison_df = pd.DataFrame({

            "분석 항목": [

                "평형 결합 비율",

                "평형 복합체 농도",

                "90% 도달 시간"

            ],

            "인플릭시맙": [

                f"{reference['theta_eq'] * 100:.2f}%",

                f"{reference['equilibrium_complex']:.5f} nM",

                f"{reference['t90']:.2f}분"

            ],

            "가상 후보": [

                f"{candidate['theta_eq'] * 100:.2f}%",

                f"{candidate['equilibrium_complex']:.5f} nM",

                f"{candidate['t90']:.2f}분"

            ]

        })

        st.dataframe(

            comparison_df,

            use_container_width=True,

            hide_index=True

        )

    # 유일한 핵심 그래프 1
    binding_fig = make_binding_figure(
        reference,
        candidate
    )

    st.plotly_chart(

        binding_fig,

        use_container_width=True,

        key="binding_graph"

    )

    st.markdown(
        "**그래프 읽기:** 처음에는 결합량이 빠르게 증가합니다. "
        "시간이 지나 평형에 가까워지면 증가 속도가 느려지고 "
        "결국 일정한 값에 가까워집니다."
    )

    st.caption(
        "평형 결합량의 90% 도달 시간은 수학적 기준값이며, "
        "실제 치료 효과 발현 시간은 아닙니다."
    )


# ============================================================
# TAB 3. 미분과 적분
# ============================================================

with tab3:

    section_heading(
        "03",
        "미분과 적분을 통한 결합 특성 분석",
        "복합체 농도의 변화율과 시간에 따른 누적 결합량을 구합니다."
    )

    st.markdown("### ① 미분: 복합체 형성 속도")

    st.write(
        "복합체 농도 C(t)를 시간에 대해 미분하면 "
        "특정 순간에 결합량이 얼마나 빠르게 증가하는지 알 수 있습니다."
    )

    st.latex(
        r"C'(t)=[Ag]_0\theta_{eq}"
        r"k_{obs}e^{-k_{obs}t}"
    )

    # 유일한 핵심 그래프 2
    derivative_fig = make_derivative_figure(
        reference,
        candidate
    )

    st.plotly_chart(

        derivative_fig,

        use_container_width=True,

        key="derivative_graph"

    )

    st.markdown("### 그래프 해석")

    st.write(
        "그래프의 처음 부분에서 변화율이 가장 높고, "
        "시간이 지나면서 변화율이 감소합니다. "
        "이는 처음에는 결합 가능한 항원이 많지만 "
        "점차 평형 상태에 가까워지기 때문입니다."
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "초기 결합 속도",
        f"{reference['initial_rate']:.6f} nM/min"
    )

    c2.metric(
        "평형에서의 결합량 변화율",
        "0에 가까움"
    )

    st.divider()

    st.markdown("### ② 적분: 누적 결합량")

    st.write(
        "일정 시간 동안 결합한 복합체의 농도를 누적하면 "
        "전체 관찰 기간에서 결합 상태가 유지된 정도를 계산할 수 있습니다."
    )

    st.latex(
        r"S=\int_0^T C(t)\,dt"
    )

    st.write(
        "지수함수 모델을 대입하면 다음과 같습니다."
    )

    st.latex(
        r"S=[Ag]_0\theta_{eq}"
        r"\left[T-\frac{1-e^{-k_{obs}T}}{k_{obs}}\right]"
    )

    c1, c2 = st.columns(2)

    c1.metric(

        "해석적 적분값",

        f"{reference['auc_analytic']:.5f} nM·min"

    )

    c2.metric(

        "수치적분값",

        f"{reference['auc_numeric']:.5f} nM·min"

    )

    st.info(
        "두 값은 각각 지수함수의 적분 공식과 사다리꼴 공식으로 계산한 결과입니다. "
        "두 값이 가까울수록 수치적분이 해석적 적분에 잘 근사한 것입니다."
    )

    st.divider()

    st.markdown("### ③ 시간 관련 지표")

    time_df = pd.DataFrame({

        "분석 항목": [

            "평형 결합량의 50% 도달 시간",

            "평형 결합량의 90% 도달 시간",

            "평형 결합량의 99% 도달 시간",

            "항체가 없는 조건의 해리 반감기"

        ],

        "시간 (분)": [

            reference["t50"],

            reference["t90"],

            reference["t99"],

            reference["off_half"]

        ]

    })

    st.dataframe(

        time_df,

        use_container_width=True,

        hide_index=True

    )

    st.caption(
        "해리 반감기는 항체가 더 이상 공급되지 않는 상황에서 "
        "기존 결합 복합체의 절반이 해리되는 이론적 시간입니다."
    )

    # 결과 CSV
    export_df = pd.DataFrame({

        "시간 (분)": reference["time"],

        "복합체 농도 (nM)": reference["complex"],

        "항원 결합 비율 (%)": reference["occupancy"],

        "복합체 변화율 (nM/min)": reference["derivative"]

    })

    if candidate is not None:

        export_df["가상 후보 복합체 농도 (nM)"] = (
            candidate["complex"]
        )

        export_df["가상 후보 결합 비율 (%)"] = (
            candidate["occupancy"]
        )

    st.download_button(

        "결합 계산 결과 CSV 저장",

        data=export_df.to_csv(
            index=False,
            encoding="utf-8-sig"
        ),

        file_name="TNF_infliximab_binding_results.csv",

        mime="text/csv",

        key="download_results"

    )


# ============================================================
# TAB 4. 결과 해석
# ============================================================

with tab4:

    section_heading(
        "04",
        "수학적 결과의 생물학적 의미",
        "계산한 값이 항체 바이오의약품 분석에서 어떤 의미를 가지는지 확인합니다."
    )

    st.markdown("### ① 결합 속도 상수")

    st.write(
        "결합 속도 상수 k_on은 항체와 항원이 결합하는 속도와 관련된 값입니다. "
        "같은 조건에서는 값이 클수록 결합이 빠르게 진행되는 경향이 있습니다."
    )

    st.markdown("### ② 해리 속도 상수")

    st.write(
        "해리 속도 상수 k_off는 결합한 항체와 항원이 분리되는 속도와 관련된 값입니다. "
        "값이 작을수록 결합 상태가 오래 유지되는 경향이 있습니다."
    )

    st.markdown("### ③ 평형 해리 상수")

    st.latex(
        r"K_D=\frac{k_{off}}{k_{on}}"
    )

    st.write(
        f"현재 적용된 인플릭시맙의 K_D는 약 "
        f"{reference['kd_nM']:.5f} nM입니다. "
        "일반적으로 K_D가 작을수록 높은 결합 친화도를 나타냅니다."
    )

    st.markdown("### ④ 시간에 따른 결합")

    st.write(
        "복합체 농도는 처음에는 증가하지만, "
        "시간이 흐르면서 평형 결합량에 가까워집니다. "
        "따라서 미분값은 시간이 지날수록 작아집니다."
    )

    st.markdown("### ⑤ 누적 결합량")

    st.write(
        f"현재 관찰 시간 동안의 누적 복합체 농도는 "
        f"{reference['auc_analytic']:.5f} nM·min입니다. "
        "이는 실제 치료 효과의 총량이 아니라, "
        "설정된 시간 동안 복합체 농도를 누적한 수학적 지표입니다."
    )

    st.divider()

    st.markdown("### 실제 바이오의약품 평가와의 연결")

    st.write(
        "항체 바이오의약품의 특성을 평가할 때는 "
        "표적 단백질에 대한 결합 친화도뿐 아니라 "
        "결합 속도와 해리 속도도 중요하게 고려됩니다. "
        "이러한 속도 상수는 SPR과 같은 실험으로 측정할 수 있습니다."
    )

    st.write(
        "이번 프로그램은 실제 측정된 결합 동역학 값을 바탕으로 "
        "복합체 형성량을 시간의 함수로 표현하고, "
        "미분과 적분을 이용해 그 변화를 정량적으로 분석하는 교육용 모델입니다."
    )

    st.warning(
        """
        해석 시 주의사항

        1. 실제 인플릭시맙은 두 개의 항원 결합 부위를 가지며,
           TNF-α는 생리적으로 삼량체를 형성합니다.
           현재 프로그램은 이를 1:1 결합 모델로 단순화합니다.

        2. 항체의 자유 농도가 일정하다고 가정합니다.
           항체가 항원보다 충분히 많은 조건에서 더 적합합니다.

        3. SPR에서 측정한 속도 상수를 사용하지만,
           실제 SPR 센서의 표면 환경을 그대로 재현하지는 않습니다.

        4. 결합 평형에 도달하는 시간은 실제 환자에게
           치료 효과가 나타나는 시간이 아닙니다.

        5. 실제 치료 효과는 세포 반응, TNF-α 수용체와의 상호작용,
           체내 약물 분포 및 제거 등 다양한 요소에 영향을 받습니다.
        """
    )

    st.markdown(
        "[실제 결합 구조: RCSB PDB 4G3Y](https://www.rcsb.org/structure/4G3Y)"
    )

    st.markdown(
        "[결합 동역학 측정 데이터: Table S7](https://files.springernature.com/getResource/40259_2025_722_MOESM1_ESM.pdf)"
    )


# ============================================================
# 20. 마무리
# ============================================================

st.divider()

st.markdown("""
<div class="hero">
    <div class="hero-tag">
        RESEARCH SUMMARY
    </div>
    <h1>항체-항원 결합을 미적분으로 분석하다</h1>
    <p>
        실제 TNF-α와 인플릭시맙의 결합 속도 상수를 활용하여
        시간에 따른 복합체 형성량을 계산하고,
        미분으로 결합 속도를 분석하며,
        적분으로 누적 결합 정도를 계산합니다.
    </p>
</div>
""", unsafe_allow_html=True)

st.caption(
    "TNF-α & Infliximab Binding Analyzer | "
    "RCSB PDB · SPR Experimental Data · "
    "Python · Streamlit · NumPy · Plotly"
)
