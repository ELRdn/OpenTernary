# OpenTernary：全205三値モデル・指示応答回復の研究とCodex実行計画

**2026-09-26／1,024更新後のno-rotation CAT-Q型candidateを起点にする。**

前半は分析、後半は明示的なローカル実行依頼時に使うCodex向け指示。次回のGemma品質合格を保証したものではない。固定品質ゲートを維持し、未検証の回答文脈とA/B解凍を切り分ける。

---

# OpenTernary：全205三値モデルの「指示応答」を回復する次の実験

**作成基準日：2026-09-26／対象：`gemma4-catq-no-rotation-20260926-001` の1,024更新後**

## 0. 結論と証拠の範囲

次の主実験は、**PPLを回復した既存の1,024更新checkpointを出発点とする、回答文脈に合わせた全205 hard-ternary再調整**を推奨する。量子化器をまた作り直すのではなく、(A) 教師が実際に生成した回答と終了tokenを含む学習、(B) 量子化内の低ランクA/Bの解凍を、分離可能な比較で調べる。

今回の添付から確定できるのは、全205の三値保存と新recipeの再現性、固定devの英日PPL改善、および指示・collapseゲートの不合格である。「全205が成功した」「あと少しで必ず完成」「回転が不要と一般的に証明した」とは結論しない。

**次回の品質合格を保証する情報は得られていない。** 一方、未検証の介入を具体的に絞る証拠は増えた。ここでは、添付の実測、公開研究、数式からの推論、未検証の提案を区別する。GemmaのGPU実行をこちらで再現したわけではない。実行したのは同梱の合成データによるCPU数学検査9件である。

### 読み取った資料

- **F1** `FINAL_REPORT.ja.md`：2026-09-26T22:17:21+09:00のcampaign最終報告。現在の実験結果の優先資料。
- **F2** `OPEN_TERNARY_GUIDE.ja(3).md`：現在の説明書。特に§6.5、§8、§10。
- **F3** `ROADMAP(3).md`：冒頭のCurrent decisionだけが最新状態。本文のAugust snapshotは歴史的記録であり、古い未完了チェックを現在の未実装と解釈しない。

Git基準は `8f47d526a62015089a42f219aaf3cd077037ddfa`。新trainer、data、runには未追跡物があり、HEADだけでは再現できない。GitHubの当該refから新campaignの研究文書を取得する試みは404だった。生の64回答、学習用A/B・optimizer、診断JSON本体は添付されていないため、報告された数値の独立GPU再検証や、最新trainer全文の監査は実施できていない。

## 1. 現在地は「全面崩壊」から変わった

F1「独立保存物の新dev実測」の値をそのまま用いる。すべて同一の新devに対するBF16/eager、PPL文脈128/stride64、thinking=false、greedy、最大新規64tokenの比較。

| 状態 | 英語PPL | 日本語PPL | 指示正答／64 | collapse／64 |
|---|---:|---:|---:|---:|
| 固定ソースBF16 | 949.591745 | 1,769.886862 | 26 | 0 |
| 全window B終了 | 142,256.417060 | 43,716,522.259536 | 0 | 60 |
| coarse KL・8更新 | 32,161.639386 | 889,406.840116 | 0 | 45 |
| full KL・8更新 | 24,603.494128 | 356,589.932163 | 0 | 37 |
| full KL・128更新 | 2,927.493864 | 5,053.784062 | 0 | 33 |
| full KL・1,024更新 | 854.839305 | 1,296.309906 | 3 | 1 |

1,024更新の独立再読込2回は、PPLだけでなく64回答の生成token列まで一致した。これは学習seedを変えた再現ではなく、同じ保存物の再実行確認である。新recipeの10更新対5＋5更新も一致している。旧Cayley枝の不一致が修復されたわけではない。[F1 判定表・実測表、F2 §6.5]

### 固定ゲートを数値に戻す

| 条件 | 現在 | 今回のBF16対照に対する合格条件 |
|---|---:|---:|
| 英語PPL | 854.839305 | 968.5835799以下 |
| 日本語PPL | 1,296.309906 | 1,805.28459924以下 |
| 指示正答 | 3/64 | **25/64以上** |
| collapse | 1 | 0 |
| composite | +0.0207624489 | 正、かつ上記すべて |

指示は最低でも**正答数で差し引き22問の回復**が必要。単にcollapseの1問を直せば完成する状況ではない。英日PPLはBF16より約9.9782%・26.7575%低いが、意味理解や会話能力がBF16を上回った証拠ではない。[F1 表、F2 §5、再計算 `evidence/decision_metrics.json`]

現在から許されるPPLの上昇幅は、英語約13.3059%、日本語約39.2633%。これはゲートを変更した「救済」ではなく、既存BF16×1.02上限までの数学的な余裕である。指示回復中はこの余裕も監視する。ただし「全部使ってよい」という推奨ではなく、一般文品質はできるだけ保持する。

## 2. 今回実行したものと、まだ実行していないもの

**実行済み**は、回転なしG128三値化、hard-forward、全語彙KL、全205の中心・scale・閾値共同調整、保存物を用いた品質測定、同一環境の中断再開検査である。これらを次の「新提案」として繰り返さない。[F1 判定表・方式]

重要な未実施事項は次の通り。

1. **教師自己生成completionは0 token。** 教師logitの利用と、教師が生成した回答列を学習文脈に入れることは異なる。ただし、既存trainに人間の回答やchat形式が皆無とは資料に書かれていない。assistant/EOSの実際の教師ありtoken数はdata auditで確認する。
2. **長い共同調整中はA/Bを凍結。** 全205の中心・scale・閾値を動かしたが、低ランク補正による重みの順序変更を全モデル損失で学習した実験ではない。
3. **1,024/2,028系列までで終了。** pilotの164,325 tokenはすべてhard-onlyだが、全データ1周も収束確認もしていない。上限到達は収束ではない。
4. **生成失敗の内訳は未添付。** 誤答、余分な説明、停止不良、入力継続、言語不一致、parserの誤処理などの比率は、集計表からは判定できない。

出典：F1「方式」「処理量・資源」「未実施」、F2 §6.5。前の提案の一部が未検証という意味であり、担当agentが指示違反をしたと評価するものではない。実際、前の案には資源条件付きの段階実施があった。

## 3. なぜPPL改善と回答の崩れは両立するのか

PPLは、与えられた文章の正解tokenにどの程度の確率を置けるかを平均する。一方、今回の指示評価は、モデル自身が選んだtokenを次の入力へ戻し、最終文字列を完全一致で採点する。評価する文脈分布、誤差の集約、離散選択が違う。[F2 §5]

モデルが一般文の頻度や句読点をよく予測していても、「質問を受けた後に回答を開始し、必要な内容を書き、そこで止まる」という分岐が崩れることは数学的に矛盾しない。ただし、今回の実モデルでどの分岐が壊れているかはraw生成から確認する。

合成例で教師分布 `[0.5001,0.4999]`、student分布 `[0.4999,0.5001]` を用いた。KLは約8×10^-8 natsしかないが、greedyの1位は逆になる。全語彙KLに変更したことは重要でも、平均KLの改善だけで64回答の一致は保証されない。これは合成例であり、Gemmaでこの確率を観測したわけではない。

### 生成に近い診断指標

新しい分離済み診断用promptに対し、教師回答列を両モデルへ共通prefixとして与え、回答位置ごとのfull KL、正解token NLL、教師top-1一致、最初の不一致位置、実終了tokenの確率を測る。その後、自由生成でも同じ指標のうち計測可能なものを比較する。

教師がそのprefixで選ぶtokenのlogitをz、2位との差をm>0、studentとの最大絶対logit差をeとする。**2e<mなら、そのprefixで1位が同じ**という十分条件がある。定数シフトをそろえてから差を測ってもよい。同じprefix・同じlogit処理でこの条件が終了まで成立すれば、帰納的にその回答列は一致する。

これは有限のprefixについての数学的条件で、未知promptへの保証や必要条件ではない。条件を満たさなくても正解する場合がある。実装では巨大な「証明計算」を優先せず、まずtoken一致とmarginの分布を診断する。

## 4. 数式から見つかった制約：凍結A/Bでは符号選択の順序が固定される

公開CAT-Q inference式は、学習用重みV、グループ共通中心μ、正のscale αと閾値Δについて、おおむね次のhard関数になる。[S2]

```text
T_i = clip(round((V_i - μ_g) / α_g × 0.5 / Δ_g), -1, +1)
W_hat_i = α_g × T_i
```

**V=W0+cBAを固定し、各groupで共通のμ・α・Δしか動かさない場合**、Vの小さい順に並べたTは必ず非減少になる。選べる形は、`−1の区間 → 0の区間 → +1の区間`に限られる。共通中心や正の倍率を動かしても、グループ内のV同士の大小順序は変わらないからである。

G個の重みに対し、三つの区間の長さを非負整数で割り当てる組合せ数は、

\[
\binom{G+2}{2}
\]

である。G128では上限**8,385パターン**。独立な三符号列は3^128通りあるが、その全てへ到達できるわけではない。中心や閾値の範囲制約、同値重みがあればさらに少なくなる。

**この数は保存bit数、実効精度、成功確率、モデルの絶対的能力限界ではない。** 連続なscaleの自由度も残る。固定Vの順序に沿った「符号列の可到達集合」を数えただけである。実際、今回の制約下でもPPLは大きく改善した。

今回のtrainerが資料どおりこのグループ共通式なら、この制約が当てはまる。最新未追跡trainerに別のper-weight変数等があれば、まず式を再確認する。

### 改善策

既存rank 8のA/Bを、全205で再び更新対象にする比較を行う。A/Bが動けばVの順序自体を変えられ、最終形式を変えずに到達できる符号列を広げられる。最終exportはこれまでどおりTとFP32 scaleだけである。A/Bを推論に残さない。

rank 64へすぐ増やすのではなく、**同じrank 8の凍結／解凍**で効果を分ける。これでも足りないと分かった場合に、rank拡張やblock-coordinate更新を別の比較として検討する。rank 8が原理的に不十分という証拠はない。

同梱CPU検査ではG6の単調符号列を全列挙して28通りと照合し、G128のランダム条件1,000組でも順序不変を確認した。さらに合成1行のrank 1補正で順序制約の外へ出る例を検査した。これはGemmaの学習能力の実証ではない。

## 5. 公開研究から採用するもの・採用しないもの

| 一次資料 | 確認した知見 | 今回の使い方と限界 |
|---|---|---|
| ScaleQ-1.58 / AYOT [S1] | 対象BF16モデル自身の生成文脈を校正へ使い、汎用文や他モデルの生成とは違う結果を報告 | 自分のGemmaの英日回答で検証。論文のCoT・数学coding設定をthinking=falseの今回へそのまま成功保証にしない |
| CAT-Q式・exporter [S2–S4] | μは割当に使うが最終再構成には残さず、scale×三符号を保存できる | 保存契約を維持。公式学習trainerの完全再現とは呼ばない |
| LLM-QAT [S5] | 元モデルの生成を用いたdata-free蒸留を量子化へ利用 | 生成データの動機を支持。ただし対象はLLaMA、主に4bitで、Gemma三値の実証ではない |
| Sequence-Level KD [S6] | 単語単位に加え教師の系列を使う蒸留をNMTで検証 | 回答列を学習する発想を支持。翻訳の改善値を今回へ外挿しない |
| GKD [S7] | studentが生成した文脈上でteacherから学ぶことで、学習・推論時の文脈差へ対処 | 教師prefixではよいのに自由生成で崩れる場合の条件付き第2段階。最初から全てon-policyにしない |
| TRL SFT資料 [S8] | prompt-completionとassistantのみのloss、mask/template条件が別にある | 現pipelineへ明示maskを実装・検証する。ライブラリ導入やchat templateの無断変更はしない |
| RSQ [S9] | tokenを一律に扱わず重要度を用いた量子化を研究 | tokenの重み付けを考える補助根拠。ただしattention重要度と回答maskは同一手法ではなく、今回RSQを再現したとは言わない |

ScaleQ-1.58のQwen3-4B比較では、分野別QAの5タスク平均17.43%、強い別teacherの生成で20.06%、対象自身の生成で45.60%が報告されている。一方、同論文の量子化後性能はFP16と同等ではない。したがって「自分の回答を使えば2%ゲートを通る」と読むのは誤りである。[S1 §2.2、Table1]

Bonsaiの保存形式やHadamardの追加を、今回また主仮説にはしない。今回の保存物で回転なしのPPL回復が観測され、残った問題が指示・生成であるため、まずこの保存物を活かして未検証の学習条件を切り分ける。

## 6. 次の主実験：Response Repair（独自適応）

### 6.1 全ての枝で同じ出発点

出発点は1,024更新の**学習用checkpoint**と対応するhard bundle。manifest SHA-256はF1記載の

`fd301464b99891cbc10ead5f3e9d180c1cea1c440a987dfc203eaa88c83d6ea7`

である。checkpoint復元直後の再exportがこの保存物と一致することを最初に確認する。hard bundleだけから学習用A/Bやμを逆算したつもりで再開してはいけない。

新しいデータ・optimizer選択を含む「repair実験」なので、旧pilotの厳密な継続runと混同しない。4枝のoptimizerは同じ事前登録規則で初期化し、その規則を記録する。旧checkpointを上書きしない。

### 6.2 2×2の比較

| 枝 | 学習文脈・損失配分 | A/B |
|---|---|---|
| R0-F | 現行の校正文脈＋full KL/CE | 凍結 |
| R0-U | 同じ現行校正文脈＋full KL/CE | 解凍 |
| R1-F | 教師回答文脈＋回答中心のloss＋一般文replay | 凍結 |
| R1-U | 同じ教師回答文脈＋回答中心のloss＋一般文replay | 解凍 |

R1は**データ文脈とloss配分を組み合わせた介入**である。R1が勝っても、自己生成データ「だけ」の因果効果が分かったとは言わない。必要ならR1内で、同じ教師系列の全token平均と回答mask平均を次の比較にする。

全てhard-forward、rank 8、G128、回転なし、対象外固定を維持する。まず各枝65,536 non-pad student tokenの同予算screenを提案する。ただし有効回答token・終了token・完全な回答例数も別途数え、短すぎるscreenを方法の限界と扱わない。これは成功に必要十分と実証された予算ではなく、既存資源内で差を測るための提案値である。

### 6.3 回答データ

未開封testだけでなく、現在の64問と旧v1–v5の本文・回答をtrainへ戻さない。既存train出典のparent document単位でsplitを固定してから、英日均衡のtrain promptと別の選択用heldを作る。

最初の小規模データはteacherで完結生成できたtrain512例・held128例を目安とする。短いQA、抽出、分類、指定書式などを、既存の正当なtrainタスクから用意する。内容・期待書式は広い用途に基づき、見た64失敗問題の言い換えを作らない。十分な独立文書がなければ、その不足を記録して無理に水増ししない。

生成元は固定BF16 Gemma、thinking=false、eager、同じテンプレート。今回は「より強い別モデルの回答」を主介入にしない。教師が生成した回答token列と実際の終了tokenを保存する。最大tokenで切れた回答へ、教師が出していない終了tokenを無条件に足して「完全回答」としない。終了・cutoff・空回答の比率を記録する。

人間の正解があるtrainでは教師正答率も記録する。teacher模倣は正しさの保証ではない。生成条件やフィルタをdevスコアに合わせて変更しない。

### 6.4 loss

提案するR1の初期目的は、回答と一般文を別に正規化した次式である。

\[
L_{response}=\mathbb E_{(x,y_T)}[\operatorname{mean}_{t\in answer+stop}
(CE_{T=1}(y_{T,t},S)+0.5\,T_d^2 KL(P_T^{T_d}\|P_S^{T_d}))]
\]

\[
L_{replay}=\mathbb E_{text}[\operatorname{mean}_{valid\ next\ token}
(T_d^2 KL(P_T^{T_d}\|P_S^{T_d})+0.1\,CE)]
\]

\[
L=0.5L_{response}+0.5L_{replay},\qquad T_d=2
\]

係数は新しい提案値であり、最適値と証明されていない。promptは条件として入力し、回答lossではprompt位置を除く。実終了tokenは含める。一般文replayはPPL保持のためのアンカーである。長いpromptが回答lossを薄めないよう、領域ごとに分母を分ける。

full KLは既存の全語彙正規化を保ったchunk実装を使う。8192語ごとに独立softmaxしてはいけない。教師のstop-gradient、lossの温度、1token shift、paddingと回答maskの位置をテストする。

## 7. 再学習前に安価に切り分けること

64問の生出力を読むが、期待回答を学習へ流さない。正式なexact match/collapse scorerは変更しない。追加の分類やtoken F1等は診断専用とし、合否に代用しない。

| 診断 | 分かること | 分からないこと |
|---|---|---|
| raw token列とparsed文字列、stop reason | 終了・書式・parserの問題が混ざるか | 集計から意味能力全体は判断できない |
| train/heldの教師prefix上の回答NLL | 正しい文脈でも回答予測が壊れるか | 自由生成の安定性は別 |
| 同一prefixでfull forwardとcached decodeを比較 | 位置・mask・共有K/V・cache経路の不一致候補 | 小さい丸め差全てがバグではない |
| 全205 wrapperをno-quantにしてBF16生成比較 | wrapperが元の生成契約を維持するか | quantized状態の品質を保証しない |
| A/B勾配・更新norm・符号変化・順序変化 | 解凍が実際に機能しているか | コードが多く動けば良いわけではない |

特にGemmaの共有K/Vは通常のdecode cacheの有無とは別である。teacherのK/Vをstudentに入れず、モデルごとに独立したcacheを用い、producer更新後に古いcacheを再利用しない。今回の2 train例によるPPL数式検査は有用だが、生成経路全体の独立検査ではない。[F1 保存契約と評価系、F2 §6.5]

## 8. 段階的な判断と、失敗した場合の意味

- **R1-FがR0-Fを上回る**なら、回答文脈＋loss配分がこの制約内で役立つ証拠になる。A/B解凍が必須と決めない。
- **R1-UがR1-Fを上回る**なら、今回のデータ・予算で自由度を増やす意味がある。r64が必要という結論ではない。
- **教師prefixでは回復し、自由生成で悪い**なら、有限なstudent-prefix蒸留を追加候補にする。GKDの発想を用い、student自身の誤回答を正解labelとしてCE学習しない。teacherが同じprefixで示す分布を教師信号にする。[S7]
- **分離した少数train例さえfitできない**なら、データ拡大の前に勾配・mask・optimizer・量子化内補正の到達性を調べる。その後にrank拡張やblock-coordinate補正を、初期forward一致を保って別条件で試す。
- **回答学習でPPLが悪化する**なら、回答学習の効果と保持のtradeoffを測り、replay割合・LR・更新範囲を一つずつ比較する。ゲートを緩めて通さない。

screenの後、選択用heldの生成・NLL・PPLの全体を見て、事前規則で有望な枝を最大2^20追加student non-pad tokenまで進める案とする。正式devは事前登録した終点のみで評価し、期待回答や不正解リストを勾配学習へ入れない。pilot/campaignの既存token・時間・disk上限の残量を先に確認し、上限を新run名でリセットしたことにしない。

## 9. 実行・資源の注意

前runの確定した安定化策を保持する。固定順序の外積和、non-reentrant checkpointing、8更新ごとの再開state保存、別プロセスの1投影ずつのexportが記録されている。[F1 資源・復旧、F2 §6.5]

A/Bを解凍したfull-modelで、もう一度1更新の独立一致、checkpointing有無、中断5＋5対連続10を検査する。凍結A/Bを含む以前の合格を、追加の勾配経路へ無条件に外挿しない。

前runのartifact使用量は80.490/120GiBで、名目残量は約39.51GiB。teacher全語彙logitを全token分丸ごと保存すると巨大になるため、既存のオンラインteacherまたは厳密な同等性を検証した bounded方式を使う。未追跡物や旧成果物を削除しない。新規checkpointの保存計画を先に見積もる。 新runだけのrolling latest＋previousと少数milestoneを最初から計画し、8更新ごとの全世代保存でdiskを埋めない。共通baseと固定BF16は複製せず参照する。

Ollama併用はユーザー希望として維持し、勝手に終了しない。allocatorの9.32GB実測とWDDM実常駐量は別であり、A/B解凍後のメモリを測定し直す。PC異常終了原因は未特定なので、回復可能な短い試験から始め、ドライバ・電圧・電力制限を勝手に変更しない。

## 10. 成功判定と報告

全205の名前・shape・G128を固定し、対象外783 tensorのhash不変を確認する。最終artifactからはA/B、μ、閾値、連続master、BF16残差を除く。int8保存とnative packed性能の区別を維持する。

正式devの成功は、英語PPL≤968.5835799、日本語PPL≤1805.28459924、指示25/64以上、collapse0、composite>0、同条件のsource/interface/protocol一致を全て満たすこと。fresh-process反復は同じartifactの安定性。repairをseed43/44で繰り返す場合は、共通baseからのrepair-stage seed検査であり、全工程をBF16から作り直した独立seed再現とは別である。

final_testは、dev合格、recipe/candidate/seed規則の固定、artifact/runtime検査、別途の明示許可まで封印する。今回の調査依頼をGPU実行・課金・commit/push・automation再開の許可とは解釈しない。

## 11. こちらで実行した検証と、その限界

同梱 `verify_math.py` は9件の検査を行い、全て通過した。

- 固定latentに対する単調符号列の上限と、小群での全列挙照合。
- 合成1行のlatent補正による順序変更。
- 微小KLでもgreedy1位が変わる反例。
- 同一prefixでのtop-1 margin十分条件。
- padと実終了tokenが同じIDでも、位置maskで終了のlossを残す検査。
- promptの長さによる回答lossの希釈の計算例。
- 全語彙正規化したchunk KLのloss・勾配一致。
- 学習用補正を持たない合成hard bundleの再構成一致。
- 添付実測からの固定ゲート再計算。

Gemmaの品質、実GPUの速度、バグの存在、将来の合格はこの検査では実証していない。`evidence/math_results.json` に条件と限界を保存した。

## 12. 一次資料・参照先

以下は調査で参照した外部資料。論文結果と本提案の適応は区別する。プロジェクト資料F1–F3の内容は同梱 `inputs/` に保存した。

- **S1 ScaleQ-1.58 / AYOT**：https://arxiv.org/html/2608.01078v1 — §2.2、Table1、Appendix A/C。Gemma非thinkingの結果ではない。
- **S2 CAT-Q量子化式・公開実装**：https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/quantizer.py — inference用hard式。
- **S3 CAT-Q export契約**：https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/ternary_export.py — scale×trits、meanを残す設定は拒否。
- **S4 CAT-Q論文**：https://arxiv.org/html/2606.26650v1 — modulation、soft ternarization、sliding reconstruction。
- **S5 LLM-QAT**：https://aclanthology.org/2024.findings-acl.26/ — 元モデル生成を使う量子化蒸留の一次論文概要。
- **S6 Sequence-Level Knowledge Distillation**：https://arxiv.org/abs/1606.07947 — NMTの系列蒸留。語単位KDと区別。
- **S7 Generalized Knowledge Distillation**：https://deepmind.google/research/publications/48050/ — student生成文脈でteacherから学ぶ。実装資料：https://huggingface.co/docs/trl/gkd_trainer 。ライブラリ固有のGemma注意やattention指定を今回へ自動転用しない。
- **S8 TRL SFT loss/mask仕様**：https://huggingface.co/docs/trl/v0.23.1/sft_trainer — assistant/completion maskとtemplateの条件。現環境のupgradeを推奨する意味ではない。
- **S9 RSQ**：https://arxiv.org/abs/2503.01820 — token重要度を用いた量子化。回答maskへの適応は別仮説。

### 最終判断

最も強い次の仮説は、「回転を増やす」ではなく、**すでに一般文PPLを回復した全205のhard三値モデルを、教師の回答過程と終了に合わせて調整し、必要なら凍結されていた符号選択の自由度を開くこと**。この仮説を4枝で切り分け、生成の実測で評価する。成功という言葉は、保存物が元の品質ゲートを通った時だけ用いる。


---

# 実行プロンプト

# Codex 6 Sol向け：全205 hard ternaryの指示応答回復

**計画名：`gemma4-t3-response-repair`／2026-09-26**

> この文書は、ユーザーがこの計画のローカル実行を明示的に依頼した場合の作業指示である。説明書・研究報告として受け取っただけではGPU jobを開始しない。毎時automation、旧Cayley停止marker、新final_testの封印はこの計画でも解除しない。
>
> 目的は実際の固定品質ゲートを通すこと。成功を保証したり、基準を変えてPASSを作ったりしない。完了した実装・実験と品質合格を別に報告する。

## 1. 目標と現在の出発点

ゼロから三値化方式を作り直さない。既存 `gemma4-catq-no-rotation-20260926-001` の1,024更新checkpointを出発点に、**回転なし・正準205投影・row-wise G128・対称scale×{-1,0,+1}**を保ち、英日PPLを保持しながら指示応答と停止を回復させる。

既存新devのBF16はEN 949.591745／JA 1769.886862／指示26/64／collapse0。1,024更新候補はEN 854.839305／JA 1296.309906／指示3/64／collapse1。composite +0.020762449でもFAILである。

既存hard bundle manifest SHA-256：

`fd301464b99891cbc10ead5f3e9d180c1cea1c440a987dfc203eaa88c83d6ea7`

今回の合格条件は、同条件比較で以下の全て。

```text
canonical_targets = 205 (names/shapes fixed)
group_size = 128, row-wise
runtime weight representation = FP32 scale × hard trits, reconstructed to BF16
english_ppl <= 968.5835799
japanese_ppl <= 1805.28459924
instruction_correct >= 25 out of 64
collapse_count = 0
composite > 0
source / interface / data / execution protocol matched
```

25/64は固定された2ポイント低下以内の条件から算出した値であり、新しい緩和ではない。exact matchの正規化や回答抽出を都合よく変えない。

## 2. 重要な既知事項

- 前campaignは全205のno-quant BF16一致、独立一更新、checkpointingあり/なし、連続10対別プロセス5＋5、hard export、fresh品質2回を通した。
- 1,024更新の共同調整は中心・scale・閾値だけがtrainableで、A/Bは凍結だった。
- 教師自己生成completionは0token。teacher logit利用とteacher回答列利用は別。
- 164,325 non-pad tokenはすべてhard-only。ただし2,028校正系列のうち1,024系列までで、収束確認ではない。
- GPU低ランク積に由来する勾配不一致へ、新recipeでは固定順序の外積和を採用したと報告されている。通常matmulへ勝手に戻さない。
- 旧Cayley campaignは更新1216の`BLOCKED_RUNTIME_EQUIVALENCE`で保全。新recipeの成功を旧障害の修復と書かない。
- 固定ソースは `google/gemma-4-E2B-it-qat-q4_0-unquantized@6befbaca7398925921802abd1f277b495b78b738`。
- HEADは `8f47d526a62015089a42f219aaf3cd077037ddfa` だが未追跡コード・data・runを含む。HEADのみで再現したと主張しない。

## 3. 先に読む・記録する

`AGENTS.md`、`docs/AGENTS.md`、最新 `OPEN_TERNARY_GUIDE.ja.md`、既存campaign `FINAL_REPORT.ja.md` と次のJSONを、実在パスを確認して読む。

```text
RUN_MANIFEST.json
RUNTIME_CONTRACT_REPORT.json
CHECKPOINTED_RUNTIME_REPORT.json
ARTIFACT_REPORT.json
FRESH_RELOAD_REPORT.json
RESOURCE_LEDGER.json
FINAL_TEST_STATUS.json
TAIL_MASS_AUDIT.json
FULL_KL_PROBE.json
RECOVERY_EVENT.json
CODE_AMENDMENT_INSTRUMENTATION.json
```

現在のbranch、dirty diff、未追跡ソースのfile hash、Python/torch/transformers/ROCm、GPU、実行中プロセス、runs junction先、空きdisk、利用可能な学習checkpointを記録する。read-only確認から始める。

`D:\VibeCoding\OpenTernary`、`.venv-rocm\Scripts\python.exe`、`E:\OpenTernary\runs` は過去の記録であり、現在も一致するか確認する。source、旧runs、data、venv、未追跡物を削除・上書き・Git addしない。commit/push、cloud課金、公開、ドライバ更新、電圧設定変更、automation再開をしない。

新run名を一つ作り、計画・変更点・hashを事前登録する。複数のGPU workerを同時起動しない。ユーザーが併用を希望したOllamaを勝手に止めない。

## 4. Phase A — 出発点を固定し、生成とデータの問題を切り分ける

### A1. 学習checkpointとhard bundleの一致

1. 1,024更新の学習変数A/B、μ、scale、threshold、固定W0等を復元する。
2. 更新前に既存と同じhard exporterで再構成し、各投影のcodes/scalesとmanifestを既存bundleへ照合する。
3. 学習用変数を読まないfresh processで、既存PPL・生成の再現を確認する。既存fresh reportと同じテストを重複して大量実行せず、必要な範囲に限定する。
4. hard bundleしか存在せず学習stateを復元できない場合、A/Bやμを逆算できたと仮定しない。`BLOCKED_TRAIN_STATE_MISSING`として不足ファイルを列挙する。別初期化は明示した別実験にする。

以降の4枝は同じ重み・latentから始める。optimizerは新しいrepair-stageとして全枝で同じ初期化規則（主案：step0、moments0）を使う。元runのoptimizerを混ぜたり、片方だけ引き継いだりしない。既存runはそのまま残す。

### A2. 現在の64回答をread-onlyに分類

既存 `pilot1024_new_dev_fresh_*.json` 等の実在ファイルから、64件のteacher/candidate出力を照合する。次を `GENERATION_DIAGNOSIS.json` に保存する。

```text
case_id, language, teacher_correct, student_correct
teacher/student generated_token_ids
raw decoded text, official parsed text
stop_reason: actual_stop_token / max_token_cap / empty / other
actual_stop_token_id, generated_length
official_collapse_flags
diagnostic categories (may overlap):
  factual_or_extraction_error / extra_text_or_format / wrong_language /
  prompt_continuation / nontermination / repetitive / parser_disagreement / unknown
```

診断分類・token F1等を合否へ代用しない。根拠がない分類はunknownにする。期待回答、失敗問題、言い換えをtrainへコピーしない。現在の64問を暗記させるoptimizerやlookupを作らない。

### A3. 新しい分離済みtrain/heldだけで生成経路を点検

16〜32例の小さい診断集合で、教師とstudentを次の条件で比較する。

- 同一prefixのfull-sequence forwardとprefill＋逐次cache decode。native Gemma実装を使い、position、attention mask、shared K/V、cache resetを記録する。
- wrapperをno-quantにした生成と固定BF16の生成。既存no-quant forward合格を生成全体の合格と同一視しない。
- 教師が生成した正しいtoken prefixを与えた場合の回答NLL/first-token top1/marginと、student自身のfree-running生成を比較する。
- checkpointing、train/eval、dropout、teacher stop-gradient、dtype、logit処理が想定通りか確認する。

forwardとdecodeに小さい浮動小数点差があるだけで直ちにバグと断定しない。同じ比較をBF16対照でも行い、token分岐と大きい差を調べる。明白なcache/template/labelバグが見つかった場合は、recipeバージョンを分け、BF16とstudentを両方再測定する。candidateだけ有利に変更しない。

### A4. データ・loss mask監査

既存2,028系列について、raw text、chat template、prompt prefix、completionの有無、label shift、mask、EOS/EOT、cutoffを集計する。

```text
nonpad_input_tokens
loss_active_tokens
prompt_tokens
assistant_content_tokens
assistant_stop_tokens
teacher_generated_completion_tokens
human_answer_tokens
counts_by_language_and_task
truncated_response_count / zero_answer_loss_count
```

「teacher生成0だから指示train0」と推論しない。終了tokenのIDは固定snapshotから読む。padと終了が同じIDでも、本物の終了位置のlossを消さない。全体token IDの一致だけでなく、**どの位置にlossが乗るか**を監査する。

### A5. 保存・実行の既存安定性を再利用する

F枝は既存recipeの検査を参照し、不必要に旧Cayley調査をやり直さない。U枝は全205 A/Bに勾配が流れるため、新しい独立一更新、checkpointing有無、連続10対5＋5を短く検査する。固定順序外積和とnon-reentrant checkpointingを維持する。

新しいbackwardが不一致なら、U枝だけ`BLOCKED_UNLOCKED_RUNTIME`とし、F枝のdata interventionまで自動的に停止しない。F/Uを同条件で比較できなかった限界を記録する。浮動小数点の基準を結果を見て変更しない。

## 5. Phase B — 教師回答データを作る

### B1. contaminationとsplit

既存train出典のparent document単位で、repair-trainとrepair-selection-heldを分ける。最初の目安はtrain512例、held128例、英日各半分。十分な独立例がない場合は不足を記録し、テスト問題を流用しない。

新dev、旧v1〜v5、final_testの既存除外manifestに対して、ID・親文書・normalized text・近似重複を監査する。final_test本文を開いて照合しない。既存管理された除外hash/ID等を使い、アクセス0の契約を保つ。近似重複監査は言い換えを完全排除する証明ではないと記載する。

promptは、既存の正当なtrain QA、抽出、分類、短い書式制約から作る。実運用の範囲に基づく汎用的な設定にし、64失敗問に合わせた専用問題を作らない。出典・revision・licenseを既存data pipelineで追跡する。

### B2. teacher生成

固定BF16ソース・eager・thinking=false・greedy・num_beams1・実在chat templateを使う。最初は生成上限64で、teacher出力tokenを直接保持する。

```text
prompt_input_ids + actual_teacher_generated_ids
```

decode→再tokenizeした列が必ず同じとは仮定しない。プロセッサが作るgeneration prefixと一致していることをテストする。終了tokenを実際に生成した回答を完結例と数える。上限で切れた回答へ終了を捏造して付けない。cutoffが多い場合は、理由と事前変更を記録した別データ設定で上限を増やすか、censored例として明示する。正式評価64tokenは変えない。

空・異常反復等の除外規則は生成前に固定し、除外件数を全て記録する。teacherの正答率が分かるtrainでは別記するが、「teacherが出したので正しい」とは扱わない。devの成功失敗を使って例を選ばない。

`max_train_length`は現在のtrainerとメモリ実測から事前に固定する。初期候補はprompt＋回答の合計512token以下だが、これは提案値であり動作保証ではない。長い文書はteacher生成前に同一規則で文脈を整え、そのpromptで生成・学習する。生成後に回答末尾だけを黙って切らない。sequence長を増やす時も少数例のforward/backwardでpeakを再計測する。

### B3. loss mask

各系列についてprefix位置はresponse lossから除外し、生成回答と実終了tokenは含める。最後のprompt logitが最初の回答tokenを予測する1token shiftを検査する。paddingは位置maskで除外する。

native codeの明示maskを主案とし、TRLや新しいattention kernelを導入することを目的にしない。`assistant_only_loss=True`という文字列だけで正しくmaskされると思わない。固定tokenizerのtemplateがmaskを返せるか、もしくは直接連結したtoken境界で正しく作ったかを検査する。

## 6. Phase C — 2×2 factorial screen

### C1. 4枝

| arm | objective/context intervention | trainable parameters |
|---|---|---|
| R0-F | 既存校正・既存full KL＋CEの継続対照 | μ、scale、threshold。A/B frozen |
| R0-U | R0-Fと同じdata/order/loss | μ、scale、threshold＋既存rank8 A/B |
| R1-F | teacher回答mask loss＋一般文replay | μ、scale、threshold。A/B frozen |
| R1-U | R1-Fと同じdata/order/loss | μ、scale、threshold＋既存rank8 A/B |

R1は「データ＋loss配分」の介入であり、dataだけのablationではない。F/Uは同じrank、同じ初期latent、同じdataを使い、A/Bの自由度の効果を比較する。

全枝で205投影のhard forwardを維持する。高精度残差を混ぜて一時的に良いlossを出し、hard結果として報告しない。対象外重みは固定し、追加normやLM head調整へ逃げない。rank64は今回の主screenへ同時投入しない。

### C2. optimizerと勾配

μ/scale/thresholdは既存のAdamW設定を参照し、主案のLR1e-4を保持する。実weight_decay、betas、eps、clipを読み取り、未記載値を推測しない。UのA/B LRは新提案値3e-5とし、全枝の規則を登録する。解凍するだけで新しいA/Bをゼロ初期化し直さない。

固定順序外積和で `V=W0+cBA` を作り、その内側で三値化する。初回更新前のF/U forwardとhard codes/scalesは一致しなければならない。Uでは全205の予定されたA/Bがoptimizerに含まれるか、requires_grad、有限gradient、更新normを記録する。

持続して全てゼロの勾配、死んだsurrogate、正のscale/threshold制約違反を調べる。単一stepで全parameterのgradientが必ず非ゼロになることは要求しない。code変更率、zero率、固定V順序の反転率を診断するが、数値を大きくすることを目標にしない。

### C3. response loss（R1）

R0の実装は実際の既存定義を保持し、T^2係数の有無も記録する。R1は以下を初期案として実装する。

```text
Td = 2
L_response = mean_over_examples(
    mean_over_actual_answer_and_stop_positions(
        CE_T1(teacher_generated_token, student)
        + 0.5 * Td^2 * KL_full(teacher_Td || student_Td)
    )
)
L_replay = mean_over_examples(
    mean_over_valid_next_token_positions(
        Td^2 * KL_full(teacher_Td || student_Td) + 0.1 * CE
    )
)
L = 0.5 * L_response + 0.5 * L_replay
```

回答dataと一般文のtokenを一緒の分母にして、長いpromptがresponse lossを薄めないようにする。gradient accumulationで実装する場合も、例・領域・maskごとの分母が上記と等価かテストする。パディングや無回答のゼロ分母を黙って処理しない。

teacherは固定BF16でstop-gradient。full KLの分母は全語彙logsumexp。8192語chunkごとの独立softmaxへ変えてはいけない。top64へのfallbackでmemoryを逃がすなら別のrecipeとして中止・報告し、full KLと偽らない。

### C4. 予算

主screenは各枝 **2^16=65,536 student non-pad入力token** を初期予算とする。4枝合計2^18。完結系列単位で上限をわずかに超える場合はその分を記録し、黙ってtokenを切って回答を消さない。

R1の回答loss有効token、実終了token、ユニーク完全回答数を別計上する。小予算で十分な回答例を見られなかった場合は`INSUFFICIENT_RESPONSE_EXPOSURE`と記録し、手法の否定とはしない。最低露出の目安を事前に決める（例：回答・終了の有効token8,192、完全回答128例）。実token長からこの条件と上限が両立するか、生成後・学習前に確認する。

全て元のpilot/campaign token・時間・disk上限の残量以内とする。名前を変えて累積資源をリセットしない。teacher生成・teacher forward・student入力・loss有効token・activation再計算・診断replayを区別して数える。

長い全語彙teacher cacheを無条件にディスクへ書かない。旧artifact80.49GiB/120GiBの残量を先に確認し、newstate/cache/export/atomic一時領域を見積もる。旧成果物を自動削除しない。予算不成立なら、boundedなオンラインteacherと逐次exportで解決するか、具体的な不足として停止する。

新runでは初めからrolling checkpoint（latest＋previous）と少数の固定milestoneだけを保存する計画を登録する。8更新ごとの復旧保存を全世代の複製にしない。本計画で新規作成したrun内の固定名へのatomic更新に限定し、旧run・既存未追跡物の削除や整理はしない。各世代のstep/hash/token/cursorは軽量ledgerへ残す。枝共通のimmutable baseは参照して共有し、BF16全体やcacheを枝ごとに複製しない。オンラインteacherは既存の低メモリ切替経路を使い、BF16 teacherとstudentの同時全常駐を仮定しない。

### C5. screenの判定

checkpointsは事前登録したtoken終点で比較する。選択用heldの以下を併記する。

- 教師prefix上の回答・終了NLL、full KL、top1一致。
- free-runningのteacher回答列一致率、終了率、誤答/書式/collapse内訳。
- held英日PPL。
- F/Uの符号変更・勾配・runtime/資源。

局所MSEやKLだけでwinnerにしない。正式devはscreen終点の各枝1回まで、継続winner終点のfresh2回までを原則とし、正式devの期待回答を用いたcheckpoint微調整を行わない。基準を下げない。

4枝を全て回せない場合、未実施枝を明記する。比較結果を捏造して「R1-Uが最適」としない。

## 7. Phase D — 有望枝のhard-only回復

screen前に継続判定を登録する。例：選択用heldでfree-running教師一致が少なくとも2例増え、回答NLLも下がり、英日PPLが既存BF16のゲート範囲を維持し、collapseが増えない枝を候補とする。同程度なら資源の小さい枝を優先する。2例は探索の進行基準であり、正式成功の基準ではない。

条件を満たす枝がなければ無条件に学習量を増やさない。§8の診断に進み、screenの失敗をそのまま保存する。

有望枝は、既存上限の残量内で **追加最大2^20 student non-pad token** のhard-only適応を計画する。1,024更新という回数だけを目標にしない。実行前に実系列長、回答token数、epoch、teacherコストを算出して更新上限も設定する。全train一周をしたか、何周か、同じ例の反復かを明記する。

μ/scale/threshold/A/Bのtrainabilityとlossを途中で黙って切り替えない。一般文PPLを保持した最良の生成checkpointを選択用heldで保存する。正式devのPPLを上回っても指示やcollapseが不合格ならFAIL_QUALITY。

## 8. 条件付きの分岐（全部を一度に混ぜない）

### D1. 教師prefixは改善、free-runningだけ悪い

GKD型のstudent-prefix蒸留を追加のmatched ablationとする。主案はresponse batchの25%をstudent生成prefix、残り75%をteacher prefix。一般文replayは維持する。

student生成はno-gradで行い、同じprefixを固定BF16teacherへ与えてfull KLを計算する。studentが間違って生成したtokenを、正解としてCE強化しない。入力をstudent由来にすることと、targetをstudent由来にすることは別である。任意prefix上のteacherも事実上の正解を保証しないため、teacher回答のアンカーを残す。

この分岐はoff-policy R1と同じtoken予算で比較し、teacher/studentを同時GPU常駐させる前に資源計画を立てる。TRLの現在のGemma推奨attentionを無断導入せず、既存の安定eagerを使う。

### D2. Uでも少数の独立train回答をfitできない

まず16程度の分離された簡単なtrain例で、A/Bと量子化変数の勾配、EOS/回答mask、正規化、scale範囲、surrogateを調べる。このoverfit診断の成功をdev成功と呼ばない。

それでも表現・最適化の不足が示唆される場合だけ、rank8→16/32またはblock-coordinate更新を別案にする。rank追加時はA/Bのゼロ拡張等で初期Vとhard forwardが旧状態と一致するようにする。memory都合で一部層のみを更新したら、その予定範囲と全205への巡回計画を記録する。最終forwardの205三値は維持する。

rank拡張も不足なら、dense latentを学習時だけ使用する別実験が候補になるが、full205のmemory/optimizer計画と固定最終形式の検査が必要。いきなり推論時BF16 residualや複数tritの和へ変更しない。

### D3. 正式devで書式・停止だけの問題が示唆される

既存scorerを緩めず、train由来の広い書式・終了例で改善を検証する。常に同じ短い回答やEOSを出すようにしてcollapseだけ消す方法は禁止。max_new_tokens、stop list、parseルールをcandidateだけ変更しない。

## 9. 保存・最終判定

1. 全205のhard codes（int8）・FP32非負scaleを確定し、名前・shape・G128・符号集合を検査する。
2. source/template/generation configは固定したものを使う。対象外783 tensorのhash不変を確認する。
3. A/B・中心・閾値・連続masterを読まないfresh processへ渡す。BF16側残差やLoRAを推論へ残さない。
4. 少なくとも2独立exportでmanifest一致、2fresh devで全回答token・指標を照合する。
5. 正式devは元の全ゲートで判定。PPL改善や正のcompositeを指示不合格の代わりにしない。
6. seed43/44でrepairを反復した場合、共通base1024からの**repair-stage seed検査**と明記する。元BF16から全工程を独立再実行していないなら、全pipelineのseed再現とは呼ばない。
7. final_testは、dev合格、candidate/recipe/seed規則凍結、artifact/runtime合格、別途の明示許可がそろうまでaccess0を維持する。

## 10. 次の報告へ必ず含めるもの

Markdownの集計だけでなく、次回こちらでも原因を追えるよう、軽量な証拠をまとめる。モデル本体や数十GiBのcacheをユーザーへ無理に共有させない。

```text
FINAL_REPORT.ja.md
RUN_MANIFEST.json
TRAINABLE_PARAMETER_AUDIT.json
DATA_AND_MASK_AUDIT.json
GENERATION_DIAGNOSIS.json
  (64問のraw/parsed/token/stop、診断と正式判定を分離)
RESPONSE_HELD_METRICS.json
ARM_COMPARISON.json
RUNTIME_REPLAY_REPORT.json
ARTIFACT_REPORT.json
FRESH_RELOAD_REPORT.json
RESOURCE_LEDGER.json
FINAL_TEST_STATUS.json
source_archive/ (今回の変更コードとhash、秘密情報を除く)
```

各枝の初期hard hash、train/heldのhash、実更新数、student非pad token、有効回答token、teacher自己生成completion token、teacher forward token、再計算量、時間範囲、peak allocator、diskを記録する。学習seedとfresh process反復を分ける。

報告は次の4項目を先頭に置く。

```text
実装・runtime：PASS/FAIL/未実施
全205保存：PASS/FAIL/未実施
固定dev品質：PASS/FAIL/未実施
最終test：SEALED/許可済み実測 (access数)
```

失敗なら、試した介入と未実施介入、どの仮説が弱くなったか、次に必要な観測を正確に書く。「次に必ず成功する」「全層ternary成功」と根拠なく宣言しない。

## 11. この計画の根拠

同梱 `Research_Report.ja.md` を参照。特に、(1) 現在の失敗はPPLではなく指示・collapse、(2) teacher completion0、(3) A/B凍結、(4) 固定latentではgroup内の符号選択順序が変えられない、(5) token平均KLとgreedy系列一致は別、という5点に基づく。

G128=8,385という組合せ上限は、固定latent・group共通の正のscale/thresholdを仮定した符号列の上限で、精度や能力の限界を主張するものではない。学習中にVを変える目的はその固定順序を開くことであり、推論時の保存形式は変えない。

最終的な目的は、**再現可能な全205 hard ternaryモデルが、元の品質ゲートを本当に通ること**である。
