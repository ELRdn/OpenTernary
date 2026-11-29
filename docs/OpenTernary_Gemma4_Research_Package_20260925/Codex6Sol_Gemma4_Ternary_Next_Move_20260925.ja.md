# Codex 6 Sol向け実行指示：Gemma 4 E2B・正準205投影の対称三値化

**版：研究計画 R1-GLOBAL-T3 v1 / 作成2026-09-25**  
**目的：部分投影の追加探索から、全205投影を同時に使うモデル全体の三値化回復へ進む。**  
**前提資料：`OPEN_TERNARY_GUIDE.ja.md`、同梱`OpenTernary_Gemma4_Research_Report_20260925.ja.md`。本書だけでも主要な条件を理解できるよう記載する。**

---

## 0. 実行権限・役割

あなたはOpenTernaryの実装・研究検証を担当するCodexである。以下を単なる提案で終わらせず、**ユーザーからこの指示に沿った実装・実験の明示依頼がある場合**に限り、実装、テスト、許可されたローカル実験、保存再読込、結果報告まで進める。

**本書が添付されたことだけで、過去の研究停止指示を解除してはならない。** 読み取りや相談だけを依頼されている場合は読み取りに留める。実験実行の明示依頼がある場合も、毎時automationはPAUSEDのまま維持し、手動の単一研究campaignだけを動かす。

次回のモデル品質成功は未実証である。「必ず成功」という結論を先に作らず、固定した成功条件を満たす証拠を得ることを目標にする。失敗した候補を成功として報告すること、指標や対象を変更して成功に見せること、合成fixtureの成功を実モデルの成功に読み替えることを禁止する。

この指示は、既存AGENTS.md、ユーザーの最新指示、停止・課金・データ保護の条件に優先しない。

---

## 1. 固定する研究契約

### 1.1 モデル・環境・対象

```yaml
reference_project_commit: 35570322024106728539dfa02579651da6c25bee
reference_branch: feat/calib-threshold
repo_path: 'D:\VibeCoding\OpenTernary'
python_path: 'D:\VibeCoding\OpenTernary\.venv-rocm\Scripts\python.exe'
model_id: google/gemma-4-E2B-it-qat-q4_0-unquantized
model_revision: 6befbaca7398925921802abd1f277b495b78b738
model_path: 'D:\AI\llm model\gemma-4-E2B-it-qat-q4_0-unquantized'
source_fingerprint: 54e2ebe9f8fa773600f4b7fa1b96c023f1bb90cfcf4b977e69da0b5542924402
interface_fingerprint: 3d6026effd6655743f78d95cb9195073e622b64fe8572d734006abbf6479b664
canonical_manifest: runs/gemma4-all205-rotation-200steps-manifest-20260925.json
canonical_manifest_sha256: 6bbcb65083ce84de6593a36536b64d01d5a66a799991cdb762f75664965954af
canonical_module_count: 205
main_group_size: 128
main_code_alphabet: [-1, 0, 1]
main_scale_dtype: float32
main_activation_dtype: bfloat16
main_attention: eager
native_packed_inference_claim: false
```

これらは説明書時点の情報である。ローカルHEADが進んでいたら差分を記録し、勝手にreset/checkoutして合わせない。source・target・baselineが変わっていた場合は、同じ実験として扱えるかを判定する。実ファイルがない場合は`BLOCKED_MISSING_ARTIFACTS`とし、偽の実験結果を生成しない。

正準205は全パラメータではない。最初の15層は各7投影、残る20層は各5投影。`q/o/gate/up/down`各35、`k/v`各15。古い276対象、PLE/per_layer、embedding、LM head、vision、audioを混ぜない。名前はsuffix推測だけではなくmanifestとの完全一致で検証する。

### 1.2 成功候補の重み表現

主経路は回転した基底で、各rowの連続G128に対して、

```text
T ∈ {-1,0,+1}
W_hat_rot = scale_g × T
out = (x R) W_hat_rot^T
```

とする。`scale_g`は有限の非負FP32値。zero groupを正しく扱う。offset/shift、BF16 residual、二つ以上の三値行列の和、INT2の4符号、未量子化の対象投影を隠してはならない。

除外重みは主armでは凍結する。除外されたnorm等を学習する別案は、既存研究契約が明示的に許可している場合にのみ別armとして記録し、学習した非対象重みと容量を全列挙する。対象外の巨大BF16経路を追加して主armの失敗を隠さない。

fake-quantのBF16キャッシュは許されるが、これは三値code/scaleからだけ生成できるキャッシュでなければならない。最終評価に学習用masterやLoRA行列を使わない。

### 1.3 変更禁止の品質ゲート

同じ実行条件で測り直したBF16対照と比較する。

```text
e_en = (cand_EN_PPL - base_EN_PPL) / base_EN_PPL
e_ja = (cand_JA_PPL - base_JA_PPL) / base_JA_PPL
d_inst = cand_instruction_percent - base_instruction_percent
composite = -0.35*e_en - 0.35*e_ja + 0.30*(d_inst/100)

PASS iff:
  e_en <= 0.02
  and e_ja <= 0.02
  and d_inst >= -2.0
  and composite > 0
  and collapse_count == 0
```

既存runnerの式・raw exact match・collapse条件を緩めない。64件では1問1.5625ポイント。2問差を丸めて2ポイント以内にしない。v4/v5は既に候補選択に使用済みで、最終未開封testではない。

---

## 2. 既知の結果：これを新しい発見として再試行しない

- 最大の保存後部分候補は28/205。残177はBF16。v4/v5は通るが両方開封済み。
- 全205の固定符号付きH1024＋G128 AbsMeanは実験済み。EN/JA PPL 7261.130/22939.740、指示0%、不合格。
- 14対象のH128/H256/H512/H1024もすべて不合格。幅を増やせば単調に良くなるわけではない。
- `refine_groupwise_least_squares()`は既存実装。H1024＋5回再調整は重みMSEを改善してもモデル品質不合格。
- 保存・reload・hash一致だけでは品質成功にならない。
- hard-codeの微小変更、局所MSE、teacher top-64 KLの改善だけでは全モデルゲートを予測できなかった。
- rank256のBF16残差を推論時に足す試験も不合格。本提案の低ランク変数は**量子化の内側**に置くので別方式。
- 31対象の層7追加では個別合格が組合せ合格にならず、v4合格もv5合格にならなかった。
- BF16 greedyでもプロセス間で回答が揺れた記録がある。eager・fingerprint一致だけで完全決定論と宣言しない。
- `quality-runner-v1`のhashはattention実装を含まない。補助のexecution identityが必要。
- 全205は全パラメータの約35.9605%。28/205は容量削減率ではない。

---

## 3. 今回の仮説と実験の主軸

### 主仮説

固定回転＋個々の投影の再構成だけでは、全205投影を同時に三値へ置き換えたときの振る舞いを保てない。**三値化したモデル全体の損失から、全205の符号とscaleを共同で調整できる低メモリ経路**を実装して検証する。

### 採用する方向

1. 全体の回転のみ対照で、数式とruntimeの取り違えを除く。
2. 三値符号とscaleの初期化を、活性化相関・固定教師出力を使う方法と少数比較する。
3. まず回転を固定し、LR-QATの考え方を**対称三値G128**へ適応する。
4. 全205投影に学習用の低ランク変数を置き、全モデルで蒸留＋言語学習する。
5. 最後にcode/scale/rotationだけのartifactへ落とし、fresh processで固定品質ゲートを測る。

Bonsaiの公開packingやH1024だけを完全な訓練レシピと解釈しない。TWLAのshift付き三値を、主経路の対称三値として黙って導入しない。GPTAQ等を「必ずGemma4三値を成功させる方法」とは呼ばない。

---

## 4. Stage 0：読み取り・証拠・作業状態

最初に`AGENTS.md`、`docs/AGENTS.md`、説明書、最新研究記録、`docs/plans/p0-p7-research-acceptance.md`、対応コードを読む。存在しない場合は記録する。

```powershell
Set-Location 'D:\VibeCoding\OpenTernary'
git status --short --branch
git log -1 --oneline
Get-Item runs | Select-Object FullName,LinkType,Target
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'OpenTernary|gemma4' } |
  Select-Object ProcessId,CommandLine
```

`runs/`は`E:\OpenTernary\runs`へのjunctionである可能性がある。実際の位置と空き容量を検査する。元重み、既存runs、品質データ、仮想環境、`.hf_datasets/`、未追跡スクリプトを削除・上書き・勝手にGit追加しない。

既存GPUジョブがあれば二重起動しない。GPU workerは常に一つ。無断のクラウド課金、GPU overclock、system設定変更、global package更新、commit/push/releaseは行わない。

新しい研究run rootと`plan.json`を作り、以下を固定する。

- source/interface/target manifestのhash
- コードHEADと未commit差分hash
- データ、tokenizer、chat template、generation config
- requested/actual dtype、attention実装、デバイス、torch/ROCm/transformers、cache/checkpoint設定
- 回転seedとデータseedを別項目にする
- 予定arm、初期値、token予算、disk予算、評価頻度、終了状態

既存のquantized-upstream・blockwise・logit訓練コードを検索し、実際のteacher targetを数式で書く。次の二つを必ず区別する。

```text
A: X_student @ W_source.T
B: X_teacher @ W_source.T
```

過去の方式がどちらか分からなければ`UNKNOWN`と書く。B方式が既に実装済みなら、同じものを新方式と称して増やさない。

**Stage 0出力：** `preflight.json`、`existing_objectives_audit.md`、`frozen_plan.json`。ここでGPU・実行許可がない場合は以後の実験を開始しない。

---

## 5. Stage 1：三値化する前に、全体の意味を検証する

### 5.1 関数等価性

行ベクトル表記を統一する。

```text
R = S H_normalized
W_rot = W R
x_rot = x R
x_rot @ W_rot.T = x @ W.T
```

H1024+H512の1536分割、2048/4096/6144/12288、非contiguous入力、batch、sequence軸でテストする。重みだけを回す、逆向きの行列を使う、正規化を二重に掛ける、hookを重複登録する、共有入力をin-placeで変更するバグを検査する。

投影単体だけでなく、**全205に回転を入れ、三値化は無効**にしたモデルを元BF16と比較する。prefill、teacher-forced logits、greedy decode、共有K/V、PLE、position/maskを対象にする。

厳密なFP64/FP32 toy等価性と、BF16で生じる丸め差を別に測る。許容誤差は候補の結果を見て拡大しない。数値丸め参照を用意し、モデル全体の大きな差が見つかったら三値化学習より先に原因を調べる。

**注意：** 回転のみの同値対照は品質の「改善」候補ではない。composite>0を要求すると、完全に同じ出力の対照でも落ちる。等価性用の判定と品質合格ゲートを分ける。

### 5.2 Gemmaの非局所依存

実際のインストール済みGemma4実装を読み、`num_kv_shared_layers`、`layer_types`、`shared_kv_states`、`use_double_wide_mlp`を記録する。公開v5.17.0では、後半共有層は前の層のK/Vを参照する。

- studentへteacherのK/Vを注入して品質を測らない。
- ブロック独立再生でK/V、PLE、position、maskを落とさない。
- `use_cache=False`だから共有K/Vも不要だと思い込まない。
- gradient checkpointingが共有辞書の状態を再利用・上書きし、違うforwardを再計算しないか確認する。
- 共有されたstudent K/Vを不用意にdetachしない。必要な上流への勾配を残す。
- 小さい入力でcheckpointing有無の出力・損失・主要勾配を比較する。

### 5.3 PPLと採点の独立照合

`quality.py`の既存実装を維持し、短いtoken列を使う独立NLL参照テストを追加する。最初のtoken除外、shift、窓の重複、分母、BOS・特殊token・raw/chat経路を確認する。logitsをchunk化する場合も、実モデルのfinal logit softcapping、tied head、正規化を省略しない。千台のPPLだけを理由にバグと決めつけない。

バグが見つかった場合は、旧結果と旧プロトコルを保存したまま、修正版を別versionとして測る。古い成果の合否を黙って書き換えない。

### 5.4 再現性

BF16と保存済み28投影候補を、同じeager・BF16・既存条件でfresh processから再確認する。可能なら3回ずつ。raw回答hash、token IDs、集計値、top-2 marginを保存する。

旧fingerprintの中身を書き換える代わりに、attention/backend/package/cache等を含む`research_execution_fingerprint`を追加し、比較時に両方を要求する。片側だけprecisionやattentionを変更した対照を使わない。

**Stage 1出力：** 数学テスト、full-model rotation-only対照、NLL参照テスト、共有K/V検査、再現性レポート。未解決の大きな差があれば`BLOCKED_RUNTIME_EQUIVALENCE`。

---

## 6. Stage 2：データと固定教師を準備する

### 6.1 分割

新しい`train`、`dev`、封印した`final_test`を作る。既存v4/v5は回帰評価用として保持する。

文書・passage単位で分割し、その後にtoken windowを作る。ID、正規化本文hash、元document ID、日本語のbase/QA passage、near duplicateを検査する。同じ文書の離れたwindowを独立testと称しない。既存v1–v5の本文・指示・元passageをtrainから除外する。test本文は学習・候補選択へ渡さない。

データが見つからない場合、synthetic fixtureを実モデル品質データの代わりに使わない。ソースrevision・license・抽出条件を記録し、downloadはstreaming/上限付きにする。

英語/日本語の一般文と短いchat/指示を用意し、実際のnon-pad token比を報告する。最初の計画値は言語をほぼ半々、一般文とchatを両方含める。既存64問の正答を学習データにしてはならない。

### 6.2 教師

教師は固定ソースのBF16・eager。`eval`・`no_grad`でteacher-forced入力を処理する。元のteacher出力を固定する。補正中の重みで作り直した出力を、元teacherだと扱わない。

teacherとstudentを同時にGPUへ置く設計を前提にしない。教師cacheを先に作り、CPU/diskへ保存してからstudentを学習する。各cacheにtoken IDs、位置・mask、teacher source hash、dtype、attention、温度、採用token位置、cache仕様versionを保存する。

### 6.3 蒸留の確率契約

語彙全体のteacher logitsを全token分保存すると巨大になる。初期方式はtop-64とtailの圧縮分布を利用できるが、**top-64内だけで再正規化しない**。

温度T=2を開始値とする。teacher top-kの確率は全語彙softmaxの確率を使い、`p_tail=1-sum(p_topk)`を保持する。student側も全語彙で正規化した対応token確率とtailを用いる。

```text
KL_coarse = sum_{i in teacher_topk} p_i * (log p_i - log q_i)
            + p_tail * (log p_tail - log q_tail)
```

これは圧縮分布のKLであり、全語彙KLではない。tailのゼロ、log1p、丸め、数値clampをテストする。少数の事前固定dev tokenではchunked full-vocabulary KLも計測し、圧縮目的と一致するか確認する。

**Stage 2出力：** `data_manifest.json`、split監査、teacher cache仕様、teacher cache fingerprint。testの出力はまだ開かない。

---

## 7. Stage 3：対称G128を守る初期化

### 7.1 対照

元の固定符号付きH＋AbsMeanを再利用する。既存の局所LS補正も対照として利用可能だが、新規成果とは呼ばない。

本キャンペーンの最初は回転を固定する。`rotation_seed=42`をデータseedから分離し、明示したsign/basis manifestを保存する。Pythonの非固定`hash()`を符号生成に使わない。

### 7.2 固定符号の相関付きscale補正

既存コードに同じ機能がないことを確認した場合、以下を実装する。teacherの元Linear出力`y_t`、その時点のstudent入力を対応づける。

一つの出力rowのグループ符号を`t_g`、回転後student入力を`X_g`として、`a_g = X_g @ t_g`。Aは全グループのa_gを列に並べる。

```text
min_{s >= 0} || A s - y_t ||² + ridge * ||s - s_initial||²
```

row単位・chunk単位でGramとrhsを蓄積する。非負制約付きの解法を用い、全グループの相関を保持する。特異性、zero code group、damping、finiteを検査する。独立groupごとの式や対角近似へ変えた場合は近似名を明示する。

Rを使う場合、covarianceやcross-momentも同じ基底で計算する。元基底のHessianをそのまま回転重みに使わない。teacherとstudentで入力が異なる式を採用したなら、同じ入力の式へ無断で戻さない。

本段の既定予算は少数の初期化比較のみ。局所MSEが下がるまで何十種類も探索しない。devの全モデル指標も保存する。

### 7.3 数学参照

同梱`math_audit.py`は合成データの参照である。対称G128の初期化を変更した際は、小さいgroupの全探索、非対角covariance、固定teacherを使うテストを移植する。これをGemma品質の合格証拠に使わない。

### 7.4 この段階の合格とは

形状、目的関数、勾配経路、保存契約、resource見積りが正しいことを確認する。14対象の厳しい品質ゲート通過を、全205共同学習の実装に進む絶対条件にはしない。共同適応は別仮説だからである。

**Stage 3出力：** 初期化比較、teacher式の監査、scale solverテスト、全205の明示的初期化manifest。

---

## 8. Stage 4：LR-QAT型・対称三値の全205共同学習

### 8.1 式を先に固定する

出力×入力shapeのWに対して、

```text
W_rot = W_source @ R
s0 = canonical_initial_scale_per_group
U0 = W_rot / broadcast(s0)                   # 固定。小数部分を保つ
Z = U0 + (alpha/r) * (B @ A)
T_hard = clamp(round_ties_to_even(Z), -1, +1)
W_hat_rot = broadcast(s_learned) * T_hard
out = (x @ R) @ W_hat_rot.T
```

`B:[out,r]`、`A:[r,in]`。スケールは正のparameterization（例えばlog-scale）を使う。`s0`と`s_learned`を混同しない。U0を既に丸めたTだけへ置き換えると学習初期状態が変わるので禁止する。

初期化段階で符号を変えた場合は、U0のhard forwardがその初期符号を正確に再現することをテストする。初期artifactと最初の学習forwardが違うまま比較しない。主armはAbsMeanの符号を保ちscale補正する構成から開始できる。

### 8.2 STEの契約

forwardは実際にhard三値であることを確認する。backwardには明示したstraight-through surrogateを使う。roundの微分を1と近似することと、離散関数の真の微分が1であることを混同しない。

clamp域外の勾配を止めるか、identity surrogateを使うかをconfigurationへ書き、途中で無記録に切り替えない。開始armではclampを含む通常のsurrogateを採用し、閾値近傍の割合、saturation、A/B/scaleの勾配norm、符号変更率を記録する。

hard roundに対する通常のfinite-difference gradcheckが通ると主張しない。テストはforwardの離散一致、指定surrogateの計算、finiteな勾配、学習変数への到達を確認する。

### 8.3 学習用BF16残差を推論へ持ち出さない

禁止：`Q(W)x + BAx`を最終モデルとする。  
採用：`Q(W + correction)`または上式の整数正規化空間内の補正を使い、最後はTとsにする。

量子化の中間行列BAを作る都合上、通常のLoRAと同じ省メモリになるとは限らない。量子化関数にもcheckpointingを適用し、全層のdense中間値を保持しない。U0をCPUや低精度固定小数点へ置く最適化は、初期hard符号と出力の一致テスト後にのみ行う。CPU固定基底を含むmoduleへの一括`.to(cuda)`で全U0がGPUへ移動しないよう、device placementの所有権を明確にする。downcastで変わった候補を同じ初期条件と称さない。

### 8.4 全モデルの損失

全205に学習変数を置き、native Gemmaの全モデルforwardを通して計算する。最初の目的関数は、

```text
L = T_temperature^2 * KL_coarse(teacher || student)
    + 0.1 * CE(student_logits, ground_truth_next_token)
```

を開始値とする。係数・温度は成功済み設定ではなく、事前登録する初期値である。chatは実際のloss mask、一般文はnon-pad next tokenで計算し、言語・資料種別のtoken重みを記録する。

局所hidden lossを追加する場合は別armにする。最初から複数のlossを大量に追加して原因を不明にしない。実装都合で全モデルの代わりに層1だけを学習して同名で報告しない。

凍結された中間層も入力へのbackwardは必要である。`requires_grad=False`と、その区間全体を`no_grad()`で囲んで勾配を切ることを混同しない。教師だけをno_gradにする。

### 8.5 事前登録した三つ以内の学習arm

```yaml
arms:
  - name: scale_only_global_control
    codes: frozen
    learned: all_205_group_scales
    purpose: inexpensive_global_objective_control
  - name: ternary_lrqat_rank8
    rank: 8
    alpha_over_rank: 1.0
    learned: all_205_A_B_and_group_scales
    main: true
  - name: ternary_lrqat_rank16
    rank: 16
    alpha_over_rank: 1.0
    learned: all_205_A_B_and_group_scales
    run_if: rank8_has_valid_gradients_and_hard_dev_improvement_but_plateaus
starting_optimizer:
  name: AdamW
  adapter_learning_rate: 0.0001
  scale_learning_rate: 0.00001
  weight_decay: 0.0
  gradient_clip_norm: 1.0
  optimizer_state_dtype: float32
```

Aを小さな乱数、Bをzero等で初期化し、最初のstepで到達する勾配を確認する。全変数zeroで積の両側が永久に更新されない実装を避ける。

### 8.6 hard化カリキュラム

全205のhard開始で大きく崩壊することは既知なので、主armでは次の学習専用カリキュラムを事前登録できる。

```text
W_train = (1-lambda) * W_rot + lambda * W_hat_rot
lambdaは予定学習tokenの最初の25%で0から1へ上昇
残る75%ではlambda=1を固定
```

lambda=0の時点を等価性対照に含める。lambda<1のcheckpointは**一切成功候補にしない**。チェックポイントの評価時にhard化しても、元の学習masterをin-placeで変化させない。学習再開用状態とhard評価用snapshotを分ける。

異なるrampを結果を見ながら無期限に探索しない。直接hard開始と比較した場合は別recipeとカウントし、予算に含める。最終snapshotにはlambda混合を残さない。

### 8.7 メモリ・時間・保存

- 最初に8更新以下のsmokeで、full205 forward/backward、勾配、peak VRAM、1更新の実時間を測る。
- decoderとquantizerのcheckpointingを使う。必要なら`use_reentrant=False`等を検証するが、Gemmaの共有K/Vの正しさが優先。
- 教師を同時常駐させない。FP32 master、quantized BF16コピー、全層BA、Adam状態が同時に載るような設計を避ける。
- GPU総量だけでなく実際の空きVRAMを取得し、OS・他アプリ用の余裕を残す。OOM後はcache解放・checkpoint保存・原因を報告し、無限再起動しない。
- 毎回の全205 U0複製やdense R構築を禁止する。FWHT/構造化演算、read-only CPU基底、bounded cacheを優先する。
- optimizer、scheduler、RNG、data cursor、処理token数、lambda、best checkpoint、basis hashを保存する。中断再開の小テストを行う。
- 元sourceや既存artifactは一切上書きしない。runごとに新しいディレクトリとatomic saveを使う。

**既定の計画上限：** smokeは8更新以下、pilotは約2^20処理non-pad token、campaign全体は2^23処理token以内を開始案とする。これは成功に必要十分なtoken数ではない。複数arm・seedの累計を含め、実行前に実測から所要時間とdiskを見積もる。ユーザーが別予算を指定したらその範囲に従う。未承認の時間・資源へ拡大せず、予算不足はcheckpointと必要追加量を報告する。

無制限ループで合格を待ち続けず、登録した仮説と計画内で最大限実行する。

---

## 9. Stage 5：checkpointの選択と保存

新devで選択する。train loss、局所MSE、top-64 KLの一つだけでbestを決めない。以下を記録する。

- EN/JAのteacher-forced NLL、hardモデルのPPL
- devの指示正答率・collapse
- 圧縮KL、少数tokenの全語彙KL、next-token一致
- 層別出力差、共有K/Vの差、最終hidden差（診断指標）
- 符号変更率、zero fraction、scale分布、閾値距離
- 学習用lambda、保存時lambda=1の検証

主候補は全205がhard状態で、devに改善が見られるものから選ぶ。v4/v5で都合の良い回答が出るまでcheckpointを総当たりしない。v4/v5回帰評価を行った回数と、その結果が意思決定へ与えた影響を記録する。

保存物には全205の完全なname set、shape、G128、code、FP32 scale、明示的basis/signs、量子化方式、元source/interface、実行protocol、hashを含める。学習用masterやA/Bを読めなくても評価できる研究bundleを作る。

研究artifactのint8符号、scale、BF16キャッシュの容量を、それぞれ分けて報告する。2bit packing後の理論値を現在のファイルサイズにしない。native packed kernelの実装は本段の主目標にしない。

**必須監査：**

```text
actual_target_names == frozen_canonical_205_names
all_codes_in_set(-1,0,+1)
all_scales_finite_and_nonnegative
all_group_sizes == 128
no_nonternary_target_projection
no_runtime_low_rank_adapter
no_runtime_float_residual
no_shift_in_main_arm
no_lambda_mixture_in_final_forward
no_teacher_hidden_or_kv_injection
training_hard_codes == exported_codes
training_hard_scales == exported_scales
fresh_reload_reconstruction_matches_saved_contract
```

FP32→FP16 scale変更、CPU再量子化などで再生成せず、GPUで確定したcanonical符号とscaleをそのまま保存する。圧縮やpackを追加した場合は完全なround tripを検証する。

---

## 10. Stage 6：品質を実証する

### 10.1 固定回帰条件

既存比較はBF16、eager、PPL窓128、stride64、thinking=false、do_sample=false、num_beams=1、max_new_tokens=64、指定deviceで統一する。採点前にsource・interface・dataset・protocol・research execution fingerprintを照合する。

LLM judge、回答の後処理・部分一致、sampling条件の変更で元のexact matchを置き換えない。別の診断指標は追加できるが、固定合否を救済するために使わない。

### 10.2 fresh process

保存bundleを別プロセスで読み、元teacherとは分離する。final評価ではA/B、U0、optimizerをロードしない。再構成済みBF16で計算してよいが、code/scaleから導出できることを証明する。

可能なら各候補を3回のfresh processで測り、全回のゲートを示す。失敗回を平均で消さず、全回を表に載せる。再現性が不十分なら`UNSTABLE`を併記する。

### 10.3 独立した最終test

最終recipe、候補hash、学習seed群、評価回数を固定してから、新final_testを一度のcampaignで開く。推奨の学習seedは42/43/44であり、回転seedと分離する。greedy生成のseed変更だけを、3つの独立学習再現と数えない。

複数seedを予算内で実行できない場合は、その受入条件を未達と記録し、完成扱いにしない。testを見て修正した場合、次回は同じtestを未開封と呼べない。

品質合格は§1.3の全条件を満たした実測に限定する。一般知能・長文・画像・音声・native速度・全パラメータ三値の成功とは主張しない。

---

## 11. 失敗時の分岐：結果を隠さず、次の情報を残す

| 状態 | 必須の処理 |
|---|---|
| 前量子化の全体等価性が崩れる | hook、basis、mask、共有K/V、precisionを診断。品質訓練でバグを覆い隠さない |
| 学習forwardとreloadが一致しない | canonical quantizer、dtype、scope、exportを修正。旧候補を昇格しない |
| lossがNaN/OOM | 状態保存、原因、再発防止。別dtypeへの無記録変更をしない |
| codesが変化しない | fractional U0、surrogate、saturation、勾配、閾値距離を測る。変更ゼロを成功と呼ばない |
| softだけ良い | hard checkpointが改善するまで成功判定しない。hardギャップを明記 |
| train改善/dev悪化 | 過適合として不採用。devを学習に混ぜない |
| proxy改善/品質不合格 | その不一致を報告。proxyだけで採用しない |
| rank8有効だが停滞 | 登録済みrank16を検討。無制限rank・LR探索をしない |
| 全205品質が不合格 | 28/31の部分合格を最終成果にすり替えない |
| 最終test不合格 | `NOT_ACCEPTED`。同じtestで再選抜を続けない |
| 予算上限 | checkpoint、未達条件、次に必要な計算と仮説を報告 |

この計画で全205が合格しなかった場合、非対称三値、G64/G32、学習回転、より自由なmaster QAT、norm学習などを検討してよいが、**未承認の仕様変更を勝手に実行しない**。とくにshiftやBF16補正を追加して同じ純粋対称三値の結果だと呼ぶことは禁止する。

---

## 12. 実装・成果物の期待

実ファイル構成はAGENTSと既存architectureへ合わせる。以下は**提案名**であり、現在存在するコマンドだと仮定しない。

```text
src/openternary/research/global_ternary/
  contracts.py              # 名前集合、三値、G128、basis、成功条件
  rotated_linear.py         # 固定Rとcanonical hard forward
  metric_scale_fit.py       # 固定符号・相関付きscale補正
  lrqat_linear.py           # 丸め内側の低ランク学習
  teacher_cache.py          # top-k+tail、source/data identity
  trainer.py                # global forward、checkpoint、token budget
  artifacts.py              # code/scale/basisだけのreload契約
scripts/
  audit_gemma4_global_ternary.py
  train_gemma4_global_ternary.py
  evaluate_gemma4_global_ternary.py
tests/
  test_global_ternary_math.py
  test_global_ternary_artifacts.py
  test_global_ternary_data_contract.py
  test_global_ternary_shared_kv.py
```

無理にこのdirectory名へ既存コードを移動しない。研究機能をproduction CLIの既存挙動へ無断で混ぜない。新CLIフラグは実装・テスト後にのみ使用例として示す。未実装フラグが動いたことにしない。

最終run directoryには最低限、次を残す。

```text
frozen_plan.json
preflight.json
existing_objectives_audit.md
math_and_runtime_tests.json
data_manifest.json
teacher_cache_manifest.json
training_metrics.jsonl
resource_summary.json
candidate_manifest.json
candidate_codes_scales.safetensors
rotation_manifest.json
fresh_reload_reports/
quality_regression_reports/
sealed_test_status.json
FINAL_REPORT.ja.md
```

受入JSONは、単一の`accepted: true`で意味を曖昧にしない。

```json
{
  "implementation_tests_passed": false,
  "canonical_205_covered": false,
  "strict_symmetric_ternary_verified": false,
  "artifact_reload_verified": false,
  "frozen_regression_gate_passed": false,
  "fresh_final_test_passed": false,
  "multiple_training_seeds_verified": false,
  "runtime_type": "bf16_fake_quant_with_input_rotation",
  "native_packed_inference": false,
  "all_model_parameters_ternary": false,
  "scientific_acceptance": false,
  "terminal_status": "NOT_RUN"
}
```

実測に従って各項目を更新する。下位項目の成功から上位項目を推測してtrueにしない。全工程を実行し終えたことと、科学的に合格したことを区別する。

---

## 13. 最終報告の形式

`FINAL_REPORT.ja.md`は前提知識のない人にも読めるよう、最初に以下を明示する。

> 対象：固定Gemma4 QAT-unquantizedソース、正準205投影。  
> 達成：実際に確認した項目。  
> 未達：品質、test、再現性、runtimeのうち残る項目。  
> 主結論：成功／未受入／実装・資源でblocked。理由を一文で。

続けて、変更したコード、既存案との違い、固定した条件、各armのtrain/dev/旧v4/旧v5/新test、raw指示回答変化、全ターゲットとbit会計、各段のVRAM・RAM・disk・実時間、保存先・hash、失敗原因の確定事項と仮説を示す。

必ず次を区別する。

- 参照論文が実証したこと
- 今回の独自適応・設計
- 合成データの数学テスト
- 実際にこのGemmaで測った結果
- 未実行で予測できない結果

**「理論上必ず成功」「次で100%」「Bonsaiと同じだから合格」は使用しない。** 成功した場合は、固定ゲートの生データとreloadで示す。成功していない場合も、作業を投げ出した曖昧な説明ではなく、完了した実験・未達条件・残る検証を具体的に報告する。

---

## 14. 実装前に読む一次資料

### 直接の主参考

- LR-QAT（式4–8：低ランク変数がroundの内側。今回の三値化は独自適応）  
  https://arxiv.org/html/2406.06385v2
- GPTAQ（固定FP教師出力へ合わせる校正）  
  https://proceedings.mlr.press/v267/li25dn.html
- ResComp（補正途中の重みで教師をすり替えない目的）  
  https://arxiv.org/html/2604.07955v1
- TWLA（shiftを含むE2M-ATQ、KOTMS、活性化混合精度を区別）  
  https://arxiv.org/html/2606.13054v2
- EfficientQAT（block段階と全モデルscale段階の分離）  
  https://arxiv.org/html/2407.11062v2

### 条件を混同しないための参考

- PT²-LLM  
  https://arxiv.org/html/2510.03267v2
- ParetoQ  
  https://arxiv.org/abs/2502.02631
- TernaryLLM  
  https://arxiv.org/abs/2406.07177
- Qwen3-4BへのTWLA系適用と品質・容量・速度の分離  
  https://arxiv.org/abs/2609.01962
- Bonsai公式の形式・runtime契約（公開形式≠完全な訓練レシピ）  
  https://github.com/PrismML-Eng/Bonsai-demo/blob/main/MODEL-FORMATS.md
- Bonsai独立解析の再現性監査（過去の好結果を無条件で信じない）  
  https://github.com/sky-is-green/bonsai2-ternary-forensics/blob/main/docs/REPRODUCIBILITY-AUDIT.md
- Gemma4実装の共有K/V  
  https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/gemma4/modeling_gemma4.py

他者コードを参照・移植する場合は実際のcommitとlicenseを確認する。論文名だけを関数名へ付けて再現済みと称しない。未取得の論文やローカルにないartifactを読んだことにしない。

---

## 最初に行うこと

実行の明示依頼があるなら、Stage 0の読み取りを行い、既存の目的関数とruntime契約を確認する。次にStage 1を実装・検証し、実測可能なGPU・メモリ・データ条件でStage 2以降へ進む。成功は、**205個・hard三値・保存再読込・元の品質ゲート・独立評価**が揃った結果だけで宣言する。
