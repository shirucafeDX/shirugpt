# セットアップ

## 現在の既定方式

最小構成はConversational Analytics APIです。`geminidataanalytics.googleapis.com`を有効化し、データエージェント・会話の作成と利用、対象BigQueryテーブルの参照とジョブ実行の権限を用意します。
`.env.example`の`ANALYSIS_BACKEND`と`ANALYTICS_*`を確認してください。データセットは`202506`、既定の対象はデータセット内の全テーブル（`ANALYTICS_TABLES=*`）です。
登録テーブルは認証主体のIAMを置き換えるものではありません。共有公開前には対象データへのアクセス権限を確認してください。
旧方式のGeminiモデル・思考予算・dry run確認についての説明は`ANALYSIS_BACKEND=gemini`に適用されます。
新方式の詳細は[Conversational Analytics方式](conversational-analytics.md)を参照してください。

[README](../README.md) の続き。詳細なセットアップ手順です。

## 1. リポジトリの取得

初めて使う場合は clone します。

```bash
git clone https://github.com/shirucafeDX/shirugpt.git
```

```bash
cd shirugpt
```

既に手元にある場合は、最新の変更を取り込みます。

```bash
git pull origin main
```

## 2. 依存パッケージ

Python 3.11 以上が必要です。

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

以下の手順は現行方式を中心に説明します。`GEMINI_*`、ローカル分析予算、dry run承認等の設定は旧経路にのみ適用されるものがあります。

## 3. GCP 側の準備

対象プロジェクトで以下の API を有効化してください。

```bash
gcloud services enable geminidataanalytics.googleapis.com cloudaicompanion.googleapis.com bigquery.googleapis.com --project <プロジェクトID>
```

旧方式または参考CountTokensを使う場合は、追加で`aiplatform.googleapis.com`を有効化します。現行方式の必要APIと権限は[公式セットアップ](https://docs.cloud.google.com/gemini/data-agents/conversational-analytics-api/enable-the-api)でも確認してください。

実行者に必要なロール:

| 用途 | ロール |
|---|---|
| BigQuery のデータ読み取り | `roles/bigquery.dataViewer` |
| クエリジョブの実行 | `roles/bigquery.jobUser` |
| データエージェントの作成 | `roles/geminidataanalytics.dataAgentCreator` |
| 状態を保持した会話の利用 | `roles/cloudaicompanion.user` |
| エージェントの利用・管理 | 操作に応じたGemini Data Analyticsロール。ログ設定の更新は`roles/geminidataanalytics.dataAgentEditor`等 |
| 旧Gemini・参考CountTokensの呼び出し | 旧経路に必要なVertex AI等の権限を別途設定 |
| 利用ログの記録（任意） | ログ用データセットに `roles/bigquery.dataEditor` |

### 利用ログを使う場合（任意）

`BQ_LOG_DATASET` を設定すると、利用者ごとのトークン量・クエリ量が
BigQuery に記録され、管理者ページ（`ADMIN_EMAILS` のメールのみ閲覧可）で
日別・月別に確認できます。設定しなければこの機能はオフになり、
アプリは従来どおり動作します。

管理者ページの「使用制限」タブから、利用者ごとに**月間の使用金額（USD）の
上限**を設定できます（個別編集・全員への一括適用の両方に対応）。
集計は旧Geminiのトークン代と取得済みBigQueryクエリ代であり、現行分析APIのAI費用は未統合です。総費用の上限保証には使えません。
未設定の利用者には既定値（`$1.00`、`src/config.py` の
`DEFAULT_MONTHLY_LIMIT_USD`）が適用されます。上限に達すると、その回答は
最後まで完了した上で、次の質問からブロックされます（毎月1日 0:00 JST に
自動的にリセット）。この判定にはログイン中のメールアドレスが必要なので、
`[auth]`（`st.login()`）を設定していない環境（ローカル開発など）では
無効になります。

> **`BQ_LOG_DATASET` の名前を `BQ_ALLOWED_DATASETS` に含めないでください。**
> 含めると全利用者の使用量が Gemini から参照可能になります。
> 混入している場合はアプリが起動時に停止して知らせます。

データセットは初回起動時に自動作成を試みますが、それには
`roles/bigquery.user`（データセット作成権限）が必要です。付与したくない場合は
事前に手で作り、そのデータセットにだけ `dataEditor` を付与してください。

```bash
bq --location=<ロケーション> mk --dataset <プロジェクトID>:shirugpt_usage_log
```

**利用者ごとに識別するには、閲覧者のログインが別途必要です。** Streamlit は
バージョン 1.42 以降、Community Cloud の閲覧者制限（Private + 許可メール）だけでは
アプリ側にメールアドレスを渡さなくなりました。利用ログ・管理者ページで
「誰が」を識別するには、Google を識別プロバイダとした `st.login()` を
自前で設定する必要があります。

1. [Google Cloud Console](https://console.cloud.google.com/apis/credentials) で
   OAuth 2.0 クライアント ID を作成する（アプリケーションの種類: ウェブアプリケーション）。
   承認済みのリダイレクト URI に、アプリの公開 URL に `/oauth2callback` を
   付けたものを登録する（例: `https://<アプリ名>.streamlit.app/oauth2callback`）。
2. Streamlit Cloud の Secrets に、既存の内容に追記する形で次を追加する
   （`client_id` と `client_secret` は 1 で発行された値。`cookie_secret` は
   ランダムな文字列を自分で用意する。**この値は Claude Code には貼り付けず、
   自分で Secrets に直接入力すること**）:

   ```toml
   [auth]
   redirect_uri = "https://<アプリ名>.streamlit.app/oauth2callback"
   cookie_secret = "（ランダムな文字列）"
   client_id = "（Google の client_id）"
   client_secret = "（Google の client_secret）"
   server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
   ```

3. 保存すると自動的に再起動する。以後、アプリを開くと「Google でログイン」
   ボタンが表示され、ログインしたメールアドレスが利用ログと管理者ページの
   識別に使われる。

### 利用者を追加する方法

新しい人がアプリを使えるようにするには、メールアドレスを
登録する必要があります。1つでも欠けると、その人は使えません。

1. **Google Cloud Console の OAuth 同意画面（テストユーザー）** —
   `https://console.cloud.google.com/auth/audience?hl=ja&walkthrough_id=bigquery--bigquery-quickstart-query-public-dataset&project=fair-solution-453613-e2`
   「OAuth 同意画面」→「対象」を開き、
   「Add user」でログインを許可するメールアドレスを追加する。登録した人のみアクセスできる。
2. **`ADMIN_EMAILS`（管理者権限が必要な場合のみ）** — Streamlit Cloud の
   Secrets（または `.env`）の `ADMIN_EMAILS` にカンマ区切りで追加する。
   管理者ページ（利用状況・使用制限の設定）を開けるかどうかだけを決める、
   1・2 とは別の権限

`[auth]` を設定しなければこのログインゲート自体が現れず、アプリは
（利用者を識別できない状態で）これまでどおり動く。ローカル開発では
通常 `[auth]` を設定しないため、影響はない。

## 4. 認証

認証方式は 2 つあります。個人の GCP アカウントで検証する場合は方式 A（ADC）、
このプロジェクト用に共有しているサービスアカウントの鍵を使う場合は方式 B です。

### 方式 A: Application Default Credentials（個人アカウントでの検証向け）

```bash
gcloud auth application-default login
```

```bash
gcloud auth application-default set-quota-project <プロジェクトID>
```

`.env` の `GOOGLE_APPLICATION_CREDENTIALS` は**空のまま**にしてください。

### 方式 B: サービスアカウントキー（共有鍵を Google Drive から取得）

本プロジェクトでは単一のサービスアカウントの鍵を Google Drive 経由で共有し、
`credentials/` に配置して使う運用にしています。同一アカウントのみで使うため、
Drive フォルダの共有範囲を個別に管理する必要はありません。

サービスアカウント鍵の保管場所:
[Google Drive](https://drive.google.com/drive/folders/1S0DochaRO3HwDqqclTJZVR-B9UEPRdEw?usp=drive_link)

- `gcp-secret-key.json` … BigQuery / Vertex AI（Gemini）共通

次の手順で配置してください。

1. 上記の Google Drive フォルダから `gcp-secret-key.json` をダウンロードする
2. リポジトリ直下に `credentials/` ディレクトリを作り、その中に置く

   ```bash
   mkdir -p credentials
   ```

   ```
   shirugpt/
   └── credentials/
       └── gcp-secret-key.json   ← ここに配置
   ```

3. `.env` にパスを書く

   ```
   GOOGLE_APPLICATION_CREDENTIALS=credentials/gcp-secret-key.json
   ```

`credentials/` と `*-key.json` などは `.gitignore` 済みです。
起動時にも「鍵ファイルが git 管理外になっているか」を `git check-ignore` で
自動チェックし、除外されていない場合は画面上に警告を表示します。
**鍵ファイルはリポジトリにコミットしないでください。** 公開範囲にかかわらず、
`git status` で `credentials/` が追跡対象に出てこないことを起動前に確認してください。

### なぜ ADC を推奨するのか

| 観点 | ADC | サービスアカウントキー |
|---|---|---|
| 実体 | OS のユーザー領域に置かれる短命トークン。自動更新される | **秘密鍵ファイルそのもの**。既定では無期限 |
| 漏洩したら | `gcloud auth application-default revoke` で即失効 | 鍵を無効化するまで悪用可能。**リポジトリに push したら即ローテーション必須** |
| 監査ログ | 個人アカウント名義で記録され、誰の操作か追える | サービスアカウント名義になり実行者を特定しづらい |
| 適する場面 | ローカル開発 | サーバー運用（ただし本来は鍵なしの SA アタッチが最善） |

鍵ファイルは「持ち出せる資産」になるため、`.gitignore` 漏れ・チャット共有・
バックアップ経由で流出する可能性があります。ローカル開発では、持ち出し可能な秘密鍵ファイルを増やさないADCを推奨します。

## 5. `.env` の作成

```bash
cp .env.example .env
```

| 変数 | 既定値 | 説明 |
|---|---|---|
| `GOOGLE_APPLICATION_CREDENTIALS` | （空） | SA キーのパス（`credentials/gcp-secret-key.json` 等）。空なら ADC を使用 |
| `GCP_PROJECT_ID` | — | 対象 GCP プロジェクト ID（必須） |
| `ANALYSIS_BACKEND` | `conversational_analytics` | 旧方式は`gemini` |
| `ANALYTICS_LOCATION` | `global` | 分析APIのリソース・エンドポイントのロケーション |
| `ANALYTICS_TABLES` | `*` | 既定データセット内の全テーブル。個別指定はカンマ区切り |
| `ANALYTICS_TIMEOUT_SECONDS` | `300` | 分析APIの呼び出しタイムアウト（1〜600秒） |
| `ANALYTICS_TRACE_DATASET` | `shirugpt_analytics_logs` | ネイティブログ専用データセット。分析対象とは分離 |
| `ANALYTICS_TRACE_TABLE` | `agent_events` | ネイティブログのテーブル名。設定だけで記録成功は保証されない |
| `BQ_LOCATION` | （空） | データセットのロケーション（例 `US`, `asia-northeast1`）。空なら自動 |
| `BQ_DEFAULT_DATASET` | `202506` | 既定のデータセット |
| `BQ_ALLOWED_DATASETS` | `202506` | **アクセスを許可するデータセットの allowlist**（カンマ区切り） |
| `VERTEX_LOCATION` | `global` | Gemini 3.8 Flashは `global` / `us` / `eu` に対応 |
| `GEMINI_MODEL` | `gemini-3.8-flash` | 旧Gemini経路・参考CountTokensのモデル。分析APIの内部モデル指定ではない |
| `GEMINI_API` | `interactions` | 状態IDで継続するAPI。旧方式は `generate_content` |
| `GEMINI_STATE_MAX_INPUT_TOKENS` | `32000` | 実入力＋直前出力＋次の差分の概算が80%に達したら要点から新状態へ引き継ぐ |
| `GEMINI_REQUEST_TIMEOUT_SECONDS` | `120` | Interactions APIの接続・読み取りの待機上限（秒）。ストリーミング受信が続けば総時間は超える。受信開始前の429のみ最大3回再試行 |
| `GEMINI_THINKING_BUDGET` | （空） | 旧2.5用。3.8では使わず、既定はLow、/effortでMedium・Highも選択可能 |
| `DRY_RUN_CONFIRM_BYTES` | `1073741824`（1GB） | 推定スキャン量がこれを超えたら実行前に確認 |
| `MAX_BYTES_BILLED` | `10737418240`（10GB） | BigQuery に渡す課金上限。超えるクエリは BigQuery 側で失敗 |
| `DEFAULT_ROW_LIMIT` | `1000` | 外側に `LIMIT` が無い場合に自動付与する行数 |
| `MAX_RESULT_ROWS` | `5000` | UI に読み込む最大行数（メモリ保護） |
| `SAMPLE_ROWS` | `500` | 旧形式の履歴保存用サンプル上限。現在の直接返却上限とは別 |
| `MAX_DIRECT_ROWS` | `100` | 推定データ予算内でCSVを直接返す行数上限 |
| `MAX_PREVIEW_ROWS` | `50` | 分析結果・詳細参照の返却行数上限 |
| `MEDIUM_RESULT_ROWS` | `1000` | 中規模と大規模の分類境界 |
| `MAX_DATA_TOKENS` | `8000` | データ返却の推定トークン上限 |
| `TARGET_DATA_TOKENS` | `4000` | 縮小時の推定トークン目標 |
| `MAX_HISTORY_TOKENS` | `16000` | 状態復元用メモの推定上限。旧APIでは送信会話全体の推定上限 |
| `ANALYSIS_TIMEOUT_SECONDS` | `3` | ローカルSQLと分析の時間確認 |
| `BQ_QUERY_TIMEOUT_SECONDS` | `120` | BigQuery結果待機の上限（秒） |
| `MAX_TOOL_ITERATIONS` | `50` | 1 ターンあたりの tool 呼び出しループ上限 |
| `BQ_LOG_DATASET` | （空） | 利用ログの記録先データセット。空で機能オフ。**allowlist に含めない** |
| `BQ_LOG_TABLE` | `usage_events` | 利用ログのテーブル名 |
| `BQ_LIMIT_TABLE` | `user_limits` | 月次使用制限のテーブル名（`BQ_LOG_DATASET` と同じデータセット内） |
| `ADMIN_EMAILS` | （空） | 管理者ページを開けるメールアドレス（カンマ区切り） |
| `ADMIN_ALLOW_LOCAL` | （空） | ローカル開発時のみ管理者ページを開く。**Cloud の Secrets に入れない** |

すべて `.env` 由来で、コードにハードコードされている値はありません。
テーブル名やカラム構成も埋め込まず、実行時に動的取得します。

## 6. 起動

### チャット履歴を有効にする場合

1. 非公開の Cloud Storage バケットを作成します。Standard、均一なバケットレベル
   アクセス、公開アクセス防止を有効にします。自動削除ルール・保持ロックは不要です。
2. アプリが使用するサービスアカウントに、そのバケットの
   `roles/storage.objectUser` を付与します。バケット全体の管理者権限は不要です。
3. `.env` または Streamlit Cloud の Secrets のトップレベルに設定を追加します。

   ```toml
   CHAT_HISTORY_BUCKET = "shirugpt-history"
   ```

4. `requirements.txt` の依存パッケージをインストールしてアプリを再起動します。
   Streamlit Cloud では既存の `gcp_service_account` 認証を再利用します。

未設定または空なら履歴保存は無効です。利用には Google OIDC ログインが必要で、
アプリはログイン済み本人のメールアドレスから履歴の保存領域を決めます。
ローカルの ADC で検証する場合は、ADC の利用者にも同じバケット権限を付与します。
ローカルで Google ログインも設定しなければ、通常のチャットは使えますが履歴は保存しません。

バケットへの保存は利用量ログとは別で、保存する内容には質問・回答・SQL・結果データが
含まれます。Soft Delete が7日なら、削除後も復元用データが7日間保持されます。

```bash
.venv/bin/streamlit run app.py --server.address 127.0.0.1
```

ブラウザで `http://localhost:8501` が開きます。

> `--server.address 127.0.0.1` を付けないと、Streamlit は既定で全ネットワーク
> インターフェースを待ち受け、同一 LAN 上の他端末から BigQuery のデータが
> 見える状態になります。ローカル実行では通常 `[auth]`（`st.login()`）を
> 設定しないため認証が効かず、誰でもアクセスできてしまいます。ループバックに
> 限定して起動してください。
