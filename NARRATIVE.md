# NARRATIVE.md — 논문 논리/주장/스토리 노트

> 새 채팅에서 `@CONTEXT.md` + `@NARRATIVE.md` 함께 첨부하면 전체 맥락 + 논문 논리 커버.
> 새로운 narrative가 나올 때마다 업데이트.

---

## 1. 핵심 Contribution

- **범용 파이프라인 실증**: CRC 특화 큐레이션 없이, 생물학적으로 정의된 CpG island promoter 패널로 동일 H-MIL 파이프라인이 6개 MCED 암종에서 작동함을 보임
- **계층적 해석의 암종별 특이성**: 동일 모델에서 attention top genes가 암종별로 달라지며, 알려진 암 메틸화 마커와 일치
- **Subtype 해석**: Gastric Tubular vs Signet ring을 attention 수준에서 구별 (CDH1/MLH1 기대)
- **MCED 임상 적용 가능성**: 조기 발견 니즈 높은 암종 (pancreas, ovarian 등) 중심

---

## 2. 마커 선택의 논리

### 왜 CpG island promoter인가
- Promoter CpG island methylation은 가장 잘 연구된 후성유전 암 마커
- 유전자 발현 조절의 핵심 위치 → 생물학적 해석 가능
- Cancer-type agnostic: 특정 암종 큐레이션 불필요

### 왜 genomic cancer gene 리스트를 마커 선택에서 제외했는가
- OncoKB/COSMIC 유전자는 체세포 돌연변이 빈도 기준 선정
- 우리 분석은 DNA methylation 기반 → 선정 근거 불일치
- 예: KRAS는 돌연변이 주요 유전자이나 promoter methylation 변화 거의 없음
- 예: SEPT9는 대표적 메틸화 마커이나 돌연변이 기반 리스트에 없음
- **결정**: OncoKB는 결과 해석/annotation용으로만 사용. Vogelstein 125개는 고전적 드라이버로 포함.

### 마커 소스별 역할
| Source | 역할 | 논문에서의 정당화 |
|---|---|---|
| Vogelstein genes | 고전적 암 드라이버의 후성유전 상태 포착 | "알려진 암 유전자의 promoter methylation 변화를 기본 포함" |
| TCGA DM cancer | 암 vs 정상의 메틸화 차이 기반 | "TCGA tissue 데이터에서 직접 차등 메틸화로 선정" |
| TCGA DM tissue of origin | 암종 간 메틸화 차이 기반 | "cancer type identification을 위한 tissue-specific marker" |
| Roadmap H3K4me3 | 장기별 active promoter 맥락 | "epigenomic landscape에서 tissue-active region 포함" |

---

## 3. 논문에 바로 쓸 수 있는 문장 (예정)

> (실험 결과 확정 후 추가)

---

## 4. 아직 실험 안 된 것 (TODO)

- [ ] TCGA 450K DM 분석 (cancer marker: all tumors vs normals)
- [ ] TCGA 450K DM 분석 (tissue of origin marker)
- [ ] 마커셋 최종 생성 (Vogelstein ∪ TCGA-DM ∪ Roadmap)
- [ ] Input_maker 수정 및 NPY 생성
- [ ] Feature 추출 + H-MIL 학습 (Task 1-3)
- [ ] Attention top genes vs known marker overlap 분석
- [ ] Gastric subtype (Tubular vs Signet ring)
