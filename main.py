
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="TNF-α Antibody Response Analyzer",
    page_icon="🧬",
    layout="wide"
)

st.title("TNF-α Antibody Response Analyzer")
st.caption("인플릭시맙의 TNF-α 결합과 시간에 따른 염증 반응을 미분방정식으로 분석하는 시뮬레이터")

st.markdown("""
이 앱은 TNF-α와 인플릭시맙의 결합 과정을 질량작용 법칙으로 모델링하고,
항체 결합률에 따른 염증 지표의 시간적 변화를 계산합니다.

※ 교육용 수학 모델이며 실제 환자의 치료 효과나 임상 결과를 예측하지 않습니다.
""")

# -------------------------
# 1. 입력 변수
# -------------------------

st.sidebar.header("분석 조건 설정")

antibody_conc = st.sidebar.slider(
    "인플릭시맙 농도 (nM)",
    min_value=0.1,
    max_value=100.0,
    value=10.0,
    step=0.1
)

kon = st.sidebar.number_input(
    "결합 속도 상수 kon (nM⁻¹·h⁻¹)",
    min_value=0.0001,
    max_value=1.0,
    value=0.01,
    step=0.001,
    format="%.4f"
)

koff = st.sidebar.number_input(
    "해리 속도 상수 koff (h⁻¹)",
    min_value=0.0001,
    max_value=1.0,
    value=0.02,
    step=0.001,
    format="%.4f"
)

emax = st.sidebar.slider(
    "최대 중화 효과 Emax",
    min_value=0.0,
    max_value=1.0,
    value=0.9,
    step=0.05
)

kout = st.sidebar.slider(
    "염증 지표 반응 속도 kout (h⁻¹)",
    min_value=0.01,
    max_value=1.0,
    value=0.15,
    step=0.01
)

total_time = st.sidebar.slider(
    "분석 시간 (h)",
    min_value=12,
    max_value=240,
    value=72,
    step=12
)

dt = 0.05

# -------------------------
# 2. 초기 조건
# -------------------------

Ag0 = 1.0       # 초기 TNF-α 농도 (nM)
B0 = 0.0        # 초기 결합 복합체 농도
R0 = 1.0        # 초기 염증 지표 (상대값)

time = np.arange(0, total_time + dt, dt)

B = np.zeros(len(time))
theta = np.zeros(len(time))
R = np.zeros(len(time))
dR = np.zeros(len(time))

B[0] = B0
theta[0] = B0 / Ag0
R[0] = R0

# -------------------------
# 3. 미분방정식 계산
# 오일러 방법
# -------------------------

for i in range(len(time) - 1):

    # 항체-항원 결합량 변화
    dB_dt = (
        kon * antibody_conc * (Ag0 - B[i])
        - koff * B[i]
    )

    B[i + 1] = B[i] + dB_dt * dt

    # 수치 오차로 인한 범위 초과 방지
    B[i + 1] = np.clip(B[i + 1], 0, Ag0)

    # TNF-α 결합 비율
    theta[i + 1] = B[i + 1] / Ag0

    # 항체 중화 작용을 반영한 염증 지표 변화
    dR_dt = kout * (
        1 - emax * theta[i] - R[i]
    )

    R[i + 1] = R[i] + dR_dt * dt
    R[i + 1] = max(R[i + 1], 0)

# 염증 지표의 순간 변화율 계산
dR = kout * (1 - emax * theta - R)

# 누적 결합 정도: 결합률-시간 그래프 아래 면적
cumulative_binding = np.zeros(len(time))

for i in range(1, len(time)):
    cumulative_binding[i] = (
        cumulative_binding[i - 1]
        + (theta[i] + theta[i - 1]) / 2 * dt
    )

# -------------------------
# 4. 분석 지표 계산
# -------------------------

equilibrium_binding = (
    kon * antibody_conc
    / (kon * antibody_conc + koff)
)

equilibrium_time_constant = 1 / (
    kon * antibody_conc + koff
)

max_binding = np.max(theta)
final_binding = theta[-1]
final_inflammation = R[-1]
final_reduction = (1 - final_inflammation) * 100

fastest_reduction_index = np.argmin(dR)
fastest_reduction_time = time[fastest_reduction_index]
fastest_reduction_rate = dR[fastest_reduction_index]

# -------------------------
# 5. 주요 결과
# -------------------------

st.subheader("분석 결과")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "최종 TNF-α 결합률",
    f"{final_binding * 100:.2f}%"
)

col2.metric(
    "최종 염증 지표",
    f"{final_inflammation:.3f}"
)

col3.metric(
    "염증 지표 감소율",
    f"{final_reduction:.2f}%"
)

col4.metric(
    "누적 결합 정도",
    f"{cumulative_binding[-1]:.2f} h"
)

st.info(
    f"염증 지표의 가장 빠른 감소 시점은 "
    f"{fastest_reduction_time:.2f}시간이며, "
    f"이때 변화율은 {fastest_reduction_rate:.4f} /h 입니다."
)

# -------------------------
# 6. 결합률 그래프
# -------------------------

st.subheader("① 시간에 따른 TNF-α 결합률")

fig1, ax1 = plt.subplots(figsize=(9, 4))

ax1.plot(
    time,
    theta * 100,
    linewidth=2,
    label="Antibody binding"
)

ax1.axhline(
    equilibrium_binding * 100,
    linestyle="--",
    label="Theoretical equilibrium"
)

ax1.set_xlabel("Time (hours)")
ax1.set_ylabel("TNF-α binding (%)")
ax1.set_title("Time-dependent antibody binding")
ax1.legend()
ax1.grid(alpha=0.25)

st.pyplot(fig1)
plt.close(fig1)

st.markdown("""
결합률 그래프를 통해 항체가 TNF-α에 결합하는 속도와
시간이 지남에 따라 평형 상태에 접근하는 양상을 확인할 수 있습니다.
""")

# -------------------------
# 7. 염증 지표 그래프
# -------------------------

st.subheader("② 시간에 따른 염증 지표 변화")

fig2, ax2 = plt.subplots(figsize=(9, 4))

ax2.plot(
    time,
    R,
    linewidth=2,
    label="Inflammation marker"
)

ax2.axhline(
    1.0,
    linestyle="--",
    label="Initial level"
)

ax2.set_xlabel("Time (hours)")
ax2.set_ylabel("Relative inflammation level")
ax2.set_title("Time-dependent inflammatory response")
ax2.legend()
ax2.grid(alpha=0.25)

st.pyplot(fig2)
plt.close(fig2)

st.markdown("""
항체 결합률이 증가하면 TNF-α의 염증 유발 작용이 억제된다고 가정합니다.
염증 지표는 이러한 변화에 즉시 반응하는 것이 아니라
일정한 반응 속도를 가지고 새로운 상태에 접근합니다.
""")

# -------------------------
# 8. 미분 분석
# -------------------------

st.subheader("③ 염증 지표의 순간 변화율")

fig3, ax3 = plt.subplots(figsize=(9, 4))

ax3.plot(
    time,
    dR,
    linewidth=2,
    label="dR/dt"
)

ax3.axhline(
    0,
    linestyle="--",
    color="gray"
)

ax3.scatter(
    fastest_reduction_time,
    fastest_reduction_rate,
    s=60,
    label="Fastest reduction"
)

ax3.set_xlabel("Time (hours)")
ax3.set_ylabel("Rate of change")
ax3.set_title("Derivative of inflammatory response")
ax3.legend()
ax3.grid(alpha=0.25)

st.pyplot(fig3)
plt.close(fig3)

st.markdown("""
도함수는 염증 지표가 시간에 따라 얼마나 빠르게 변하는지 나타냅니다.
도함수가 음수이면 염증 지표가 감소하고,
0에 가까워지면 감소 속도가 느려지고 있음을 의미합니다.
""")

# -------------------------
# 9. 누적 결합 정도
# -------------------------

st.subheader("④ 시간에 따른 누적 결합 정도")

fig4, ax4 = plt.subplots(figsize=(9, 4))

ax4.plot(
    time,
    cumulative_binding,
    linewidth=2,
    label="Cumulative binding"
)

ax4.set_xlabel("Time (hours)")
ax4.set_ylabel("Cumulative binding (hours)")
ax4.set_title("Accumulated antibody binding")
ax4.legend()
ax4.grid(alpha=0.25)

st.pyplot(fig4)
plt.close(fig4)

st.markdown("""
누적 결합 정도는 결합률을 시간에 대해 누적한 값으로,
항체가 분석 시간 동안 TNF-α에 결합해 있었던 정도를 비교하는 지표입니다.
""")

# -------------------------
# 10. 결과 데이터
# -------------------------

st.subheader("시간별 계산 데이터")

result_df = pd.DataFrame({
    "Time (h)": time,
    "Binding fraction": theta,
    "Binding (%)": theta * 100,
    "Inflammation level": R,
    "dR/dt": dR,
    "Cumulative binding (h)": cumulative_binding
})

st.dataframe(
    result_df.iloc[::max(1, int(1 / dt))].round(4),
    use_container_width=True
)

csv = result_df.to_csv(index=False).encode("utf-8-sig")

st.download_button(
    label="분석 데이터 CSV 다운로드",
    data=csv,
    file_name="TNF_antibody_analysis.csv",
    mime="text/csv"
)

# -------------------------
# 11. 모델의 한계
# -------------------------

with st.expander("모델의 가정과 한계 확인"):
    st.markdown("""
    1. 인플릭시맙의 농도는 분석 시간 동안 일정하다고 가정했습니다.
    2. TNF-α와 항체의 결합은 단순한 1:1 결합 모델로 표현했습니다.
    3. 항체가 결합한 TNF-α는 염증 유발 작용을 하지 않는다고 가정했습니다.
    4. 염증 지표는 항체 결합률에 비례해 변화하는 단순화된 모델을 사용했습니다.
    5. 실제 인체에서는 면역세포, 여러 사이토카인, 조직 환경 등이 함께 작용하므로
       이 모델만으로 실제 치료 효과를 예측할 수 없습니다.
    """)
