# Indy7 모델 출처와 변환

Neuromeka의 `indy_description` 패키지 버전 1.0.0에서 **indy7**을 가져왔다. 같은 저장소의 `indy7_v2`와 별개 모델이다. V3도 포함하지 않는다. 사용자 장비의 명판과 펌웨어, 툴 보정값은 확인되지 않았다. [고정 커밋의 제조사 패키지](https://github.com/neuromeka-robotics/indy-ros/tree/7be1222271981e3a59e2ab73ae15792355b2b0e5/src/indy_description)

| 로컬 자산 | 공식 패키지 내 경로 |
| --- | --- |
| `indy7.urdf` | `urdf_files/indy7.urdf` |
| `visual/Indy7_{0..6}.stl` | `meshes/indy7/visual/` |
| `collision/Indy7_{0..6}.stl` | `meshes/indy7/collision/` |
| `package.xml` | `package.xml` |

권리 표기는 제조사의 패키지 메타데이터를 보존했다. `package.xml`은 라이선스를 **BSD**라고 기재한다. 해당 커밋의 저장소에는 별도 LICENSE 전문과 BSD 세부 변형이 없다. URDF의 메시 경로는 로컬 모델 폴더 기준 상대 경로로 바꿨다. `git-blobs.txt`는 원본 URDF, STL, 메타데이터의 상류 Git blob SHA-1을 기록한다. [패키지 라이선스 표기](https://github.com/neuromeka-robotics/indy-ros/blob/7be1222271981e3a59e2ab73ae15792355b2b0e5/src/indy_description/package.xml)

## 좌표와 관성

* `world → link0`가 항등변환이다. URDF의 joint0…joint5 순서, 각 child frame의 +Z 회전축, 영점, 원점 xyz와 고정축 RPY를 그대로 사용한다. 길이와 질량은 m와 kg, 모델 내부 관절각은 rad이다. STL에 추가 배율을 적용하지 않는다.
* 관절 제한은 1~5축 ±175°, 6축 ±215°이다. URDF의 축별 속도 상한은 150/150/150/180/180/180 °/s, effort 상한은 431.97/431.97/197.23/79.79/79.79/79.79 N·m이다. 모델에는 관절 범위와 actuator 힘 제한이 들어 있다. 작업의 이동 속도는 소프트웨어 궤적 설정을 따른다.
* `link6 → flange`는 URDF의 고정 `tcp` 조인트다. `link6` 기준 [0, 0, 0.06] m, 회전 0이다. SDK 기본 TCP로 이 지점을 가정했다. 설정의 TCP 평행이동과 고정축 XYZ 회전은 이 flange 기준이다. 모든 관절각 0, TCP 오프셋 0에서 base 기준 위치는 [0, -0.1865, 1.3275] m이고 자세는 항등회전이다.
* 각 링크의 질량, 질량중심, 6개 관성 성분을 URDF에서 읽는다. MuJoCo는 관성텐서를 주축으로 대각화한다. 테스트에서 각 링크의 좌표계로 복원해 원본 텐서와 대조한다.
* 시각 메시와 제조사의 저폴리 충돌 메시를 따로 사용한다. 외부 물체와의 충돌은 MuJoCo의 볼록 충돌 형상을 따른다. 제어 시험을 위해 로봇 내부 자기충돌은 꺼 뒀다. Viewer에서 geom group 3을 켜면 충돌 메시를 볼 수 있다.

## 제조사 예제에서 기록한 TCP와 대조

제조사의 레거시 `indydcp_examples.ipynb`에 저장된 Indy7 관절각과 TCP의 두 쌍을 입력 데이터로 사용했다. 노트북 SHA-256은 `dc2b9aabd0ba926e4a41a2f8e773f6adf96395f01a7c7697f8bb376a059495b5`다. [제조사 예제 ZIP](https://s3.ap-northeast-2.amazonaws.com/download.neuromeka.com/Examples/indydcp_example.zip)

| 자세 | 기록 TCP xyz (m) | 공식 URDF 기본 TCP xyz (m) | 회전행렬 간 각도 |
| --- | --- | --- | --- |
| 1 | 0.18651942, 0.34998710, 0.52200721 | 0.18651942, 0.34998710, 0.52150721 | < 0.000001° |
| 2 | 0.17082336, 0.34996463, 0.39802629 | 0.17082336, 0.34996463, 0.39752629 | < 0.000001° |

두 자세 모두 기준 프레임에서 시뮬레이션의 Z가 0.500 mm 작았다. 두 표본 모두 공구가 아래쪽을 향하므로 베이스 높이, 플랜지 길이, 당시의 TCP 보정 중 어느 항이 원인인지 구분할 수 없다. 기본값은 공식 URDF를 유지한다. 회전은 기록의 [u, v, w]를 고정축 XYZ로 해석해 비교했다. 같은 행렬에도 여러 오일러 각이 가능하다. 자세 1의 기록은 약 [0, −179.99936, 89.99682]°이며 일반적인 주값 표현은 [−180, −0.00064, −90.00318]°이다.

## 제어기와 접촉

궤적 목표는 관절 범위 안에서 계산한다. 모델의 중력·코리올리 보상과 목표 속도 항을 위치 서보의 입력으로 합산하며, 피드백을 포함한 최종 액추에이터 토크에 축별 URDF effort 상한이 적용된다.

URDF의 점성 감쇠 0.1을 사용한다. URDF 마찰값 10.0을 실측 Coulomb 마찰로 해석할 근거가 없어 `frictionloss`는 0으로 두었다. 위치 서보의 kp/kv와 armature는 시뮬레이션 튜닝값이다. 실물 모터·감속기·제조사 모션 제어기의 식별값은 없다. 공구의 질량과 크기는 설정값이며, 접촉·마찰·당구공 타격은 실험 검증하지 않았다.

`assets/scene.xml`은 바닥·광원·시점과 정적 물체를 두는 장면 파일이다. `src/indy_sim/model.py`가 실행할 때 여기에 로봇과 설정한 공구를 삽입한다. 추가 카메라는 `worldbody` 안에 MuJoCo `camera` 요소로 작성할 수 있다.
