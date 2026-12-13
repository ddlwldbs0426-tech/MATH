
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from io import StringIO
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist

# ==================================================
# 1. 기본 화면 설정
# ==================================================

st.set_page_config(
    page_title="TNF-α Antibody Evaluation",
    page_icon="🧬",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
div[data-testid="stMetric"] {
    background-color: #F5F8FC;
    border: 1px solid #E5EAF1;
    padding: 12px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("TNF-α Antibody Evaluation System")
st.caption(
    "Infliximab · PDB 4G3Y · "
    "3D Structure / Binding / Biological Activity / Inflammation"
)

st.info(
    "교육용 분석 프로그램입니다. 3차원 구조는 공개 PDB 자료를 사용하며, "
    "결합 및 염증 반응은 설정한 가정값을 바탕으로 계산합니다. "
    "실제 의약품의 임상적 효능을 판정하는 프로그램은 아닙니다."
)


# ==================================================
# 2. PDB 구조 데이터 불러오기 및 분석
# ==================================================

PDB_URL = "https://files.rcsb.org/download/4G3Y.pdb"


@st.cache_data(show_spinner=False)
def load_pdb():

    response = requests.get(PDB_URL, timeout=40)
    response.raise_for_status()

    pdb_text = response.text

    if "ATOM" not in pdb_text:
        raise ValueError("PDB 원자 좌표를 찾을 수 없습니다.")

    return pdb_text


@st.cache_data(show_spinner=False)
def analyze_structure(pdb_text):

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        "4G3Y",
        StringIO(pdb_text)
    )

    model = structure[0]
    available_chains = list(model.child_dict.keys())

    # PDB 파일의 체인 이름 확인
    if all(x in model for x in ["L", "H", "C"]):
        light_chain = "L"
        heavy_chain = "H"
        tnf_chain = "C"

    elif all(x in model for x in ["A", "B", "C"]):
        light_chain = "A"
        heavy_chain = "B"
        tnf_chain = "C"

    else:
        raise ValueError(
            "예상한 항체 및 TNF-α 체인을 찾지 못했습니다. "
            f"확인된 체인: {available_chains}"
        )

    def extract_atoms(chain_ids):

        coordinates = []
        labels = []

        for chain_id in chain_ids:

            for residue in model[chain_id]:

                # 표준 아미노산 잔기만 분석
                if residue.id[0] != " ":
                    continue

                for atom in residue:

                    # 수소 원자 제외
                    if atom.element in ["H", "D"]:
                        continue

                    coordinates.append(atom.coord)

                    labels.append(
                        (
                            chain_id,
                            residue.resname,
                            residue.id[1]
                        )
                    )

        return np.array(coordinates), labels

    tnf_coords, tnf_labels = extract_atoms([tnf_chain])

    fab_coords, fab_labels = extract_atoms(
        [light_chain, heavy_chain]
    )

    if len(tnf_coords) == 0 or len(fab_coords) == 0:
        raise ValueError("분석할 원자 좌표가 비어 있습니다.")

    # TNF-α와 Fab의 원자 간 거리 계산
    distances = cdist(tnf_coords, fab_coords)

    minimum_distance = float(np.min(distances))

    # 5 Å 이내의 원자 쌍 확인
    contact_i, contact_j = np.where(distances <= 5.0)

    residue_pairs = set()
    tnf_interface = set()
    fab_interface = set()

    for i, j in zip(contact_i, contact_j):

        residue_pairs.add(
            (tnf_labels[i], fab_labels[j])
        )

        tnf_interface.add(tnf_labels[i])
        fab_interface.add(fab_labels[j])

    return {
        "minimum_distance": minimum_distance,
        "contact_pairs": len(residue_pairs),
        "tnf_residues": len(tnf_interface),
        "fab_residues": len(fab_interface),
        "chains": {
            "light": light_chain,
            "heavy": heavy_chain,
            "tnf": tnf_chain
        }
    }


# ==================================================
# 3. 3차원 구조 시각화
# ==================================================

def create_3d_view(pdb_text, analysis):

    import py3Dmol

    chains = analysis["chains"]

    view = py3Dmol.view(
        width=900,
        height=550
    )

    view.addModel(pdb_text, "pdb")

    # TNF-α
    view.setStyle(
        {"chain": chains["tnf"]},
        {"cartoon": {"color": "#4389C8"}}
    )

    # Fab 경쇄
    view.setStyle(
        {"chain": chains["light"]},
        {"cartoon": {"color": "#E6B84A"}}
    )

    # Fab 중쇄
    view.setStyle(
        {"chain": chains["heavy"]},
        {"cartoon": {"color": "#E58A62"}}
    )

    view.setBackgroundColor("#FFFFFF")
    view.zoomTo()

    return view._make_html()


# ==================================================
# 4. 사이드바 - 분석 조건
# ==================================================

st.sidebar.header("시뮬레이션 조건")

st.sidebar.caption(
    "모든 수치는 실제 실험값이 아닌 가정값입니다."
)

antibody_conc = st.sidebar.slider(
    "항체 농도 (nM)",
    min_value=0.1,
    max_value=100.0,
    value=10.0,
    step=0.1
)

kon = st.sidebar.number_input(
    "결합 속도 상수 kon",
    min_value=0.0001,
    max_value=2.0,
    value=0.0200,
    step=0.001,
    format="%.4f"
)

koff = st.sidebar.number_input(
    "해리 속도 상수 koff",
    min_value=0.0001,
    max_value=2.0,
    value=0.0500,
    step=0.001,
    format="%.4f"
)

emax = st.sidebar.slider(
    "최대 중화 효과 Emax",
    min_value=0.0,
    max_value=1.0,
    value=0.90,
    step=0.05
)

kout = st.sidebar.slider(
    "염증 지표 반응 속도 kout",
    min_value=0.01,
    max_value=1.0,
    value=0.12,
    step=0.01
)

analysis_hours = st.sidebar.slider(
    "분석 시간",
    min_value=12,
    max_value=240,
    value=72,
    step=12
)

ec50 = st.sidebar.number_input(
    "가정한 EC50 (nM)",
    min_value=0.01,
    max_value=200.0,
    value=8.0,
    step=0.5
)

hill_n = st.sidebar.number_input(
    "Hill 계수",
    min_value=0.2,
    max_value=4.0,
    value=1.0,
    step=0.1
)


# ==================================================
# 5. 미분방정식 및 오일러 방법 계산
# ==================================================

dt = 0.05

time = np.arange(
    0,
    analysis_hours + dt,
    dt
)

# 항체 결합률
theta = np.zeros(len(time))

# 상대 염증 지표
response = np.zeros(len(time))

theta[0] = 0.0
response[0] = 1.0

for i in range(len(time) - 1):

    # 항체 결합률의 순간 변화율
    dtheta_dt = (
        kon * antibody_conc * (1 - theta[i])
        - koff * theta[i]
    )

    # 오일러 방법으로 다음 시점의 결합률 계산
    theta[i + 1] = np.clip(
        theta[i] + dtheta_dt * dt,
        0.0,
        1.0
    )

    # 염증 지표의 순간 변화율
    dresponse_dt = kout * (
        1 - emax * theta[i] - response[i]
    )

    # 오일러 방법으로 다음 시점의 염증 지표 계산
    response[i + 1] = max(
        0.0,
        response[i] + dresponse_dt * dt
    )


# ==================================================
# 6. 주요 계산 결과
# ==================================================

KD = koff / kon

equilibrium_binding = (
    kon * antibody_conc
) / (
    kon * antibody_conc + koff
)

final_binding = theta[-1]
final_response = response[-1]

inflammation_reduction = (
    1 - final_response
) * 100

# 염증 지표의 도함수
dresponse = kout * (
    1 - emax * theta - response
)

# 가장 빠르게 감소하는 시점
fastest_index = int(np.argmin(dresponse))

fastest_time = time[fastest_index]
fastest_rate = dresponse[fastest_index]


# ==================================================
# 7. 농도-반응 함수
# ==================================================

concentrations = np.logspace(
    -2,
    2.5,
    180
)

dose_effect = (
    emax * concentrations ** hill_n
) / (
    ec50 ** hill_n + concentrations ** hill_n
)

current_effect = (
    emax * antibody_conc ** hill_n
) / (
    ec50 ** hill_n + antibody_conc ** hill_n
)


# ==================================================
# 8. 화면 탭 구성
# ==================================================

tabs = st.tabs([
    "종합 대시보드",
    "① 3D 구조 분석",
    "② 결합 특성",
    "③ 생물학적 활성",
    "④ 시간별 염증 반응",
    "⑤ 결론 및 종합 평가"
])


# ==================================================
# TAB 1. 종합 대시보드
# ==================================================

with tabs[0]:

    st.subheader("항체 평가 종합 결과")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "항체 농도",
        f"{antibody_conc:.1f} nM"
    )

    col2.metric(
        "최종 결합률",
        f"{final_binding * 100:.1f}%"
    )

    col3.metric(
        "최종 염증 지표",
        f"{final_response * 100:.1f}%"
    )

    col4.metric(
        "염증 지표 감소율",
        f"{inflammation_reduction:.1f}%"
    )

    st.markdown("### 평가 항목")

    summary = pd.DataFrame([
        ["3차원 구조", "원자 간 거리 및 접촉 잔기 분석"],
        ["결합 특성", "결합률, 해리 상수, 평형 결합률"],
        ["생물학적 활성", "농도에 따른 중화 효과 모델"],
        ["염증 반응", "미분방정식을 이용한 시간별 변화 분석"]
    ], columns=["분석 영역", "분석 내용"])

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### 현재 분석 결과")

    st.write(
        f"현재 설정에서 항체의 최종 결합률은 "
        f"{final_binding * 100:.1f}%로 계산되었으며, "
        f"염증 지표는 초기값을 100으로 설정했을 때 "
        f"{final_response * 100:.1f}%로 나타났습니다."
    )

    st.write(
        f"염증 지표가 가장 빠르게 감소하는 시점은 "
        f"약 {fastest_time:.1f}시간입니다."
    )

    st.warning(
        "위 결과는 설정한 가정값에 따른 수학적 시뮬레이션이며, "
        "실제 인플릭시맙의 실험 또는 임상 결과가 아닙니다."
    )


# ==================================================
# TAB 2. 3D 구조 분석
# ==================================================

with tabs[1]:

    st.subheader("인플릭시맙 Fab와 TNF-α의 3차원 구조")

    st.write(
        "PDB 4G3Y에 등록된 항체 Fab 절편과 TNF-α의 복합체 구조입니다."
    )

    try:

        with st.spinner("3차원 구조 데이터를 불러오는 중..."):

            pdb_text = load_pdb()

            structure_result = analyze_structure(
                pdb_text
            )

        html = create_3d_view(
            pdb_text,
            structure_result
        )

        components.html(
            html,
            height=570,
            scrolling=False
        )

        st.markdown(
            """
            <span style="color:#4389C8;">● TNF-α</span>
            &nbsp;&nbsp;
            <span style="color:#E6B84A;">● Fab 경쇄</span>
            &nbsp;&nbsp;
            <span style="color:#E58A62;">● Fab 중쇄</span>
            """,
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "최소 원자 간 거리",
            f"{structure_result['minimum_distance']:.2f} Å"
        )

        col2.metric(
            "5 Å 이내 잔기 쌍",
            structure_result["contact_pairs"]
        )

        col3.metric(
            "Fab 접촉 잔기 수",
            structure_result["fab_residues"]
        )

        st.write(
            f"TNF-α 접촉 잔기 수: "
            f"{structure_result['tnf_residues']}개"
        )

        st.caption(
            "5 Å 이내 접촉은 구조적 근접성을 확인하기 위한 기준이며, "
            "그 자체로 결합 친화도를 의미하지는 않습니다."
        )

    except Exception as error:

        st.error("3차원 구조를 불러오거나 분석하지 못했습니다.")

        st.code(str(error))

        st.write(
            "인터넷 연결, PDB 다운로드 상태, "
            "requirements.txt의 py3Dmol 및 biopython 설치 여부를 확인하세요."
        )


# ==================================================
# TAB 3. 결합 특성
# ==================================================

with tabs[2]:

    st.subheader("항원-항체 결합 특성 분석")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "평형 해리 상수 KD",
        f"{KD:.3f} nM"
    )

    col2.metric(
        "이론적 평형 결합률",
        f"{equilibrium_binding * 100:.1f}%"
    )

    col3.metric(
        "분석 종료 시점 결합률",
        f"{final_binding * 100:.1f}%"
    )

    st.latex(
        r"K_D = \frac{k_{off}}{k_{on}}"
    )

    st.latex(
        r"\frac{d\theta}{dt}"
        r"=k_{on}[Ab](1-\theta)-k_{off}\theta"
    )

    st.write(
        "KD는 결합 속도와 해리 속도의 비율로 계산하며, "
        "단순 결합 모델에서는 결합과 해리의 균형을 나타냅니다. "
        "일반적으로 KD가 작을수록 높은 결합 친화도를 의미합니다."
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(
        time,
        theta * 100,
        linewidth=2.5,
        label="Binding occupancy"
    )

    ax.axhline(
        equilibrium_binding * 100,
        linestyle="--",
        label="Equilibrium binding"
    )

    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Binding (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)


# ==================================================
# TAB 4. 생물학적 활성
# ==================================================

with tabs[3]:

    st.subheader("항체 농도에 따른 중화 효과")

    st.latex(
        r"E(C)=\frac{E_{max}C^n}{EC_{50}^n+C^n}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "최대 효과 Emax",
        f"{emax * 100:.0f}%"
    )

    col2.metric(
        "가정한 EC50",
        f"{ec50:.2f} nM"
    )

    col3.metric(
        "현재 농도의 모델 효과",
        f"{current_effect * 100:.1f}%"
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(
        concentrations,
        dose_effect * 100,
        linewidth=2.5
    )

    ax.axvline(
        antibody_conc,
        linestyle="--",
        label="Current concentration"
    )

    ax.set_xscale("log")
    ax.set_xlabel("Antibody concentration (nM)")
    ax.set_ylabel("Modelled neutralization effect (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "EC50는 최대 효과의 절반에 해당하는 효과를 나타내는 "
        "농도 매개변수입니다. KD는 결합 친화도와 관련된 값이고, "
        "EC50는 기능적 반응과 관련된 값이므로 서로 구분해야 합니다."
    )

    st.caption(
        "이 농도-반응 곡선은 가정한 Hill 모델이며, "
        "실제 세포 중화 시험 결과가 아닙니다."
    )


# ==================================================
# TAB 5. 시간별 염증 반응
# ==================================================

with tabs[4]:

    st.subheader("항체 작용에 따른 염증 지표의 시간별 변화")

    st.latex(
        r"\frac{dR}{dt}"
        r"=k_{out}(1-E_{max}\theta(t)-R(t))"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "최종 염증 지표",
        f"{final_response * 100:.1f}%"
    )

    col2.metric(
        "초기 대비 감소율",
        f"{inflammation_reduction:.1f}%"
    )

    col3.metric(
        "가장 빠른 감소 시점",
        f"{fastest_time:.1f}시간"
    )

    # 결합률과 염증 지표 변화
    fig, ax1 = plt.subplots(figsize=(9, 4))

    ax1.plot(
        time,
        theta * 100,
        linewidth=2.5,
        label="TNF-α binding (%)"
    )

    ax1.set_xlabel("Time (hours)")
    ax1.set_ylabel("Binding (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()

    ax2.plot(
        time,
        response * 100,
        linewidth=2.5,
        label="Relative inflammation (%)"
    )

    ax2.set_ylabel("Relative inflammation (%)")
    ax2.set_ylim(0, 105)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="center right"
    )

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### 염증 지표의 순간 변화율")

    fig, ax = plt.subplots(figsize=(9, 3.5))

    ax.plot(
        time,
        dresponse,
        linewidth=2.3
    )

    ax.axhline(
        0,
        linestyle="--"
    )

    ax.scatter(
        fastest_time,
        fastest_rate,
        zorder=3
    )

    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("dR/dt")
    ax.grid(alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        f"염증 지표가 가장 빠르게 감소하는 시점은 "
        f"{fastest_time:.1f}시간이며, 이때의 도함수는 "
        f"{fastest_rate:.4f}입니다."
    )

    st.write(
        "도함수가 음수이면 염증 지표가 감소하고, "
        "0에 가까워지면 감소 속도가 완만해지는 것으로 해석합니다."
    )

    # 계산 데이터 다운로드
    result_data = pd.DataFrame({
        "Time_hours": time,
        "Binding_fraction": theta,
        "Inflammation_relative": response,
        "Inflammation_derivative": dresponse
    })

    st.download_button(
        "시간별 분석 데이터 CSV 다운로드",
        data=result_data.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="TNF_inflammation_analysis.csv",
        mime="text/csv"
    )


# ==================================================
# TAB 6. 결론 및 종합 평가
# ==================================================

with tabs[5]:

    st.subheader("항체 바이오의약품 분석 결과")

    st.markdown("### 1. 구조적 분석")

    st.write(
        "PDB 4G3Y의 3차원 구조를 이용하여 "
        "인플릭시맙 Fab와 TNF-α의 공간적 결합 관계를 분석합니다. "
        "원자 간 거리 계산을 통해 두 단백질이 접촉하는 부위를 "
        "수치적으로 나타낼 수 있습니다."
    )

    st.markdown("### 2. 항체 결합 특성")

    col1, col2 = st.columns(2)

    col1.metric(
        "평형 해리 상수 KD",
        f"{KD:.3f} nM"
    )

    col2.metric(
        "최종 결합률",
        f"{final_binding * 100:.1f}%"
    )

    st.write(
        "결합 속도와 해리 속도를 이용해 항체의 결합률을 "
        "시간의 함수로 나타냈습니다. 또한 평형 해리 상수를 "
        "계산하여 결합과 해리의 균형을 수치적으로 분석했습니다."
    )

    st.markdown("### 3. 염증 반응 분석")

    col1, col2 = st.columns(2)

    col1.metric(
        "최종 염증 지표",
        f"{final_response * 100:.1f}%"
    )

    col2.metric(
        "가장 빠른 감소 시점",
        f"{fastest_time:.1f}시간"
    )

    st.write(
        "항체 결합률에 따른 염증 지표의 변화를 "
        "미분방정식으로 표현했습니다. 도함수를 통해 "
        "염증 지표가 가장 빠르게 감소하는 시점을 구하고, "
        "시간에 따른 반응 속도의 변화를 분석했습니다."
    )

    st.divider()

    st.markdown("### 최종 결론")

    st.write(
        "이번 프로그램에서는 단백질의 3차원 구조를 시각화하는 데서 "
        "나아가 원자 간 거리 계산을 통해 항체와 항원 사이의 "
        "공간적 접촉 관계를 수치화했습니다. 또한 항체의 결합 과정을 "
        "미분방정식으로 표현하고, 결합률의 변화가 염증 지표의 "
        "시간적 변화와 어떻게 연결되는지 분석했습니다. "
        "이를 통해 미분이 생명 현상의 변화 속도를 정량적으로 "
        "해석하고 항체 바이오의약품의 기능을 분석하는 데 "
        "활용될 수 있음을 확인할 수 있었습니다."
    )

    st.markdown("### 탐구의 한계와 확장 방향")

    st.write(
        "이번 프로그램은 단순화된 1:1 결합 모델을 사용했기 때문에 "
        "실제 TNF-α의 삼량체 구조와 체내 항체 분포, 제거 과정, "
        "다양한 세포 신호를 모두 반영하지는 못합니다. "
        "후속 탐구에서는 실제 결합 실험이나 세포 기반 중화 시험에서 "
        "얻은 시간·농도별 데이터를 활용해 모델을 검증하고, "
        "항체 농도와 결합·해리 속도 중 어떤 변수가 염증 지표의 "
        "변화에 가장 큰 영향을 주는지 비교할 수 있습니다."
    )


# ==================================================
# 9. 하단 안내
# ==================================================

st.divider()

st.caption(
    "구조 출처: RCSB Protein Data Bank, PDB 4G3Y."
)

st.caption(
    "본 프로그램은 교육용 단순화 모델입니다. "
    "실제 인체 내 항체의 작용을 완전히 재현하지 않습니다."
)
