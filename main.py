
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import py3Dmol
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist
from io import StringIO
import streamlit.components.v1 as components

# ==========================================
# 기본 설정
# ==========================================

st.set_page_config(
    page_title="TNF-α Antibody Analyzer",
    page_icon="🧬",
    layout="wide"
)

st.title("TNF-α Antibody Analyzer")
st.caption("Infliximab · Protein Structure · Differential Equation")

# ==========================================
# PDB 구조 불러오기
# ==========================================

@st.cache_data
def load_structure():

    url = "https://files.rcsb.org/download/4G3Y.pdb"

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    pdb_text = response.text

    if "ATOM" not in pdb_text:
        raise ValueError("PDB 구조 데이터를 확인할 수 없습니다.")

    return pdb_text


# ==========================================
# 3D 구조 시각화
# ==========================================

def show_3d_structure(pdb_text):

    viewer = py3Dmol.view(
        width=650,
        height=460
    )

    viewer.addModel(pdb_text, "pdb")

    # TNF-alpha: chain C
    viewer.setStyle(
        {"chain": "C"},
        {
            "cartoon": {
                "color": "#3985C8"
            }
        }
    )

    # Infliximab Fab light chain: chain A
    viewer.setStyle(
        {"chain": "A"},
        {
            "cartoon": {
                "color": "#E7B84B"
            }
        }
    )

    # Infliximab Fab heavy chain: chain B
    viewer.setStyle(
        {"chain": "B"},
        {
            "cartoon": {
                "color": "#E58A55"
            }
        }
    )

    viewer.setBackgroundColor("white")
    viewer.zoomTo()

    return viewer._make_html()


# ==========================================
# 단백질 구조의 거리 분석
# ==========================================

def analyze_structure(pdb_text):

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        "TNF_Infliximab",
        StringIO(pdb_text)
    )

    model = structure[0]

    tnf_atoms = []
    fab_atoms = []

    tnf_residues = []
    fab_residues = []

    # 수소 원자는 제외하고 거리 계산
    for chain_id in ["A", "B", "C"]:

        chain = model[chain_id]

        for residue in chain:

            if residue.id[0] != " ":
                continue

            for atom in residue:

                if atom.element in ["H", "D"]:
                    continue

                if chain_id == "C":
                    tnf_atoms.append(atom.coord)
                    tnf_residues.append(
                        f"C:{residue.resname}{residue.id[1]}"
                    )

                else:
                    fab_atoms.append(atom.coord)
                    fab_residues.append(
                        f"{chain_id}:{residue.resname}{residue.id[1]}"
                    )

    tnf_coords = np.array(tnf_atoms)
    fab_coords = np.array(fab_atoms)

    # 모든 TNF-alpha 원자와 Fab 원자 사이 거리
    distances = cdist(tnf_coords, fab_coords)

    min_distance = float(np.min(distances))

    # 5 Å 이내 원자 쌍을 이루는 잔기 쌍
    atom_pairs = np.where(distances <= 5.0)

    residue_pairs = set()

    for i, j in zip(atom_pairs[0], atom_pairs[1]):

        residue_pairs.add(
            (
                tnf_residues[i],
                fab_residues[j]
            )
        )

    return min_distance, len(residue_pairs)


# ==========================================
# 사이드바: 분석 조건
# ==========================================

st.sidebar.header("분석 조건")

antibody_conc = st.sidebar.slider(
    "항체 농도 (nM)",
    0.1, 100.0, 10.0, 0.1
)

kon = st.sidebar.number_input(
    "결합 속도 상수 kon",
    min_value=0.0001,
    max_value=1.0,
    value=0.02,
    step=0.001,
    format="%.4f"
)

koff = st.sidebar.number_input(
    "해리 속도 상수 koff",
    min_value=0.0001,
    max_value=1.0,
    value=0.05,
    step=0.001,
    format="%.4f"
)

emax = st.sidebar.slider(
    "최대 중화 효과",
    0.0, 1.0, 0.9, 0.05
)

kout = st.sidebar.slider(
    "염증 지표 반응 속도",
    0.01, 1.0, 0.12, 0.01
)

total_time = st.sidebar.slider(
    "분석 시간 (시간)",
    12, 240, 72, 12
)

# ==========================================
# 미분방정식 계산
# ==========================================

dt = 0.05

time = np.arange(
    0,
    total_time + dt,
    dt
)

# 초기 조건
theta = np.zeros(len(time))
R = np.zeros(len(time))

theta[0] = 0.0
R[0] = 1.0

# TNF-alpha 결합률 미분방정식
for i in range(len(time) - 1):

    dtheta = (
        kon * antibody_conc * (1 - theta[i])
        - koff * theta[i]
    )

    theta[i + 1] = np.clip(
        theta[i] + dtheta * dt,
        0,
        1
    )

    # 염증 지표 변화 미분방정식
    dR = kout * (
        1 - emax * theta[i] - R[i]
    )

    R[i + 1] = max(
        0,
        R[i] + dR * dt
    )

# 염증 지표 순간 변화율
dR_dt = kout * (
    1 - emax * theta - R
)

# ==========================================
# 구조 데이터 분석
# ==========================================

st.subheader("① 실제 항체-항원 3차원 구조")

st.markdown(
    "PDB 4G3Y · Infliximab Fab – TNF-α"
)

try:

    pdb_text = load_structure()

    left, right = st.columns([1.55, 1])

    with left:

        html = show_3d_structure(pdb_text)

        components.html(
            html,
            height=470,
            scrolling=False
        )

        st.markdown(
            """
            <div style="display:flex; gap:18px; font-size:13px;">
            <span style="color:#3985C8;">● TNF-α</span>
            <span style="color:#E7B84B;">● Fab 경쇄</span>
            <span style="color:#E58A55;">● Fab 중쇄</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    with right:

        min_dist, contact_count = analyze_structure(
            pdb_text
        )

        st.markdown("**구조적 분석 결과**")

        st.metric(
            "최소 원자 간 거리",
            f"{min_dist:.2f} Å"
        )

        st.metric(
            "5 Å 이내 접촉 잔기 쌍",
            f"{contact_count}개"
        )

        st.markdown(
            """
            <div style="
                background:#F2F6FA;
                padding:14px;
                border-radius:10px;
                font-size:13px;
                color:#344054;
            ">
            TNF-α와 인플릭시맙 Fab 사이의
            원자 좌표를 이용해 공간적 거리를 계산했습니다.
            최소 거리는 두 분자의 가장 가까운 원자 사이의 거리이며,
            접촉 잔기 쌍은 원자 간 거리가 5 Å 이하인 잔기 조합입니다.
            </div>
            """,
            unsafe_allow_html=True
        )

except Exception as e:

    st.error(
        "3차원 구조 데이터를 불러오지 못했습니다. "
        "인터넷 연결과 설치 패키지를 확인해 주세요."
    )

    st.caption(str(e))

# ==========================================
# 수학적 분석
# ==========================================

st.divider()

st.subheader("② 항체 작용에 따른 염증 반응 분석")

st.markdown(
    "항체의 결합률과 염증 지표의 변화를 하나의 그래프에서 비교합니다."
)

# 주요 결과
final_binding = theta[-1] * 100
final_inflammation = R[-1] * 100

initial_inflammation = R[0] * 100

reduction = (
    (initial_inflammation - final_inflammation)
    / initial_inflammation
) * 100

# 가장 빠른 감소 시점
fastest_index = np.argmin(dR_dt)

fastest_time = time[fastest_index]

fastest_rate = dR_dt[fastest_index]

c1, c2, c3 = st.columns(3)

c1.metric(
    "최종 항체 결합률",
    f"{final_binding:.1f}%"
)

c2.metric(
    "최종 염증 지표",
    f"{final_inflammation:.1f}%"
)

c3.metric(
    "초기 대비 염증 지표 감소율",
    f"{reduction:.1f}%"
)

# ==========================================
# 핵심 그래프 하나
# ==========================================

fig, ax1 = plt.subplots(figsize=(10, 4.8))

ax1.plot(
    time,
    theta * 100,
    color="#E58A55",
    linewidth=2.5,
    label="TNF-alpha binding"
)

ax1.set_xlabel(
    "Time (hours)",
    fontsize=11
)

ax1.set_ylabel(
    "Antibody binding (%)",
    color="#C87542"
)

ax1.tick_params(
    axis="y",
    labelcolor="#C87542"
)

ax1.set_ylim(0, 105)

ax2 = ax1.twinx()

ax2.plot(
    time,
    R * 100,
    color="#3985C8",
    linewidth=2.5,
    label="Inflammation marker"
)

ax2.set_ylabel(
    "Relative inflammation (%)",
    color="#3985C8"
)

ax2.tick_params(
    axis="y",
    labelcolor="#3985C8"
)

ax2.set_ylim(0, 105)

ax1.set_title(
    "Antibody Binding and Inflammatory Response",
    fontsize=13,
    pad=15
)

ax1.grid(
    alpha=0.2
)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="center right",
    frameon=False
)

fig.tight_layout()

st.pyplot(
    fig,
    use_container_width=True
)

plt.close(fig)

# ==========================================
# 미분 분석 결과
# ==========================================

st.markdown(
    f"""
    **미분 분석 결과**

    염증 지표가 가장 빠르게 감소하는 시점은
    **{fastest_time:.2f}시간**이며,
    해당 시점의 순간 변화율은
    **{fastest_rate:.4f} /시간**입니다.
    """
)

# ==========================================
# 수학적 모델
# ==========================================

with st.expander("적용한 수학적 모델"):

    st.latex(
        r"\frac{{d\theta}}{{dt}}"
        r"=k_{{on}}[Ab](1-\theta)-k_{{off}}\theta"
    )

    st.caption(
        "θ: TNF-α 결합률, [Ab]: 항체 농도"
    )

    st.latex(
        r"\frac{{dR}}{{dt}}"
        r"=k_{{out}}(1-E_{{max}}\theta-R)"
    )

    st.caption(
        "R: 상대적 염증 지표"
    )

    st.caption(
        "두 미분방정식은 오일러 방법으로 수치적으로 계산했습니다."
    )

# ==========================================
# 모델의 한계
# ==========================================

with st.expander("모델의 한계"):

    st.write(
        """
        이 앱은 항체의 결합과 염증 반응의 관계를
        이해하기 위한 교육용 수학 모델입니다.

        실제 TNF-α는 삼량체를 형성하고 항체와의 결합도
        단순한 1:1 결합으로 완전히 설명되지 않습니다.

        또한 실제 인체의 항체 농도, 면역세포 반응,
        염증 신호 전달 과정은 훨씬 복잡합니다.

        따라서 입력한 결합 속도 상수와 농도는
        실제 인플릭시맙의 임상 측정값이 아닌
        시뮬레이션을 위한 가정값입니다.
        """
    )

st.caption(
    "Structure source: RCSB Protein Data Bank · PDB 4G3Y"
)

