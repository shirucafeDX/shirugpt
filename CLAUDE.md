# 開発時のガイド

コミット件名は[AGENTS.md](AGENTS.md)に従う。pushはユーザーの依頼・承認がある場合に行う。

## 開発・公開フロー

- 通常は `dev` で開発し、ローカル起動・変更に応じたテストと動作確認を行う。
- コミット後、ユーザーの依頼・承認に基づいて `dev` をpushする。
- 公開の依頼・承認がある場合に `dev` を `main` へマージしてpushし、Streamlit Community Cloudの対象アプリを **Reboot** して公開後の動作を確認する。
- 公開作業後は `dev` に戻る。コミット・pushの依頼だけでRebootまで行わない。
- 共通のブランチ運用・コミット規則は[AGENTS.md](AGENTS.md)を正とする。開発者向けの手順は[README](README.md#開発公開フロー)を参照する。

## 認証と実行

- `credentials/`配下の秘密鍵の中身を読まない。存在・パスの確認にとどめる。
- `.env`・Secrets・鍵をコミットしない。リポジトリの公開範囲に依存せず`.gitignore`を確認する。
- リポジトリは`shirucafeDX/shirugpt`へ移転済み。旧URLへの依存を追加しない。
- ローカルでOIDC未設定ならログインゲートは無効。起動はループバックに限定する。

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
.venv/bin/streamlit run app.py --server.address 127.0.0.1
.venv/bin/python -m unittest discover -s tests -q
```

実API試験はBigQuery・分析APIを利用する。通常の単体テストと区別する。設定・権限は[セットアップ](docs/setup.md)を参照。

## 現在の構成

既定は`ANALYSIS_BACKEND=conversational_analytics`。`app.py`から`src/conversational_analytics.py`の`build_agent`で経路を選ぶ。質問とAPI会話参照を送り、受信SQL・結果・グラフ・公開イベントを表示・保存する。対象は既定データセットの実在する全テーブル（`ANALYTICS_TABLES=*`）で、スキーマも登録する。

- 指示更新だけで既存のAPI会話を作り直さない。開始時の指示・会話参照を維持し、変更は新規会話から適用する。対象テーブル・接続先・実行設定の変更は新規開始を案内して停止する。
- 読み取り範囲はIAMで制御する。API内部のSQLへアプリの`sql_guard`・dry run承認が適用されるとは説明しない。
- 受信SQL・ジョブがすべての内部処理を網羅するとは保証しない。思考・圧縮全文の代わりに推測を実行記録として表示しない。
- 最終回答後にSQL・表が届く場合があるため、ストリームを最後まで読む。途中切断を自動再送しない。
- 回答数値の検閲・差し替えは撤廃済み。選択式確認は指定JSONを既存フォームへ変換する。
- 表の明示指定時は回答欄に表を表示し、APIのグラフはそのまま描画する。

旧方式は`ANALYSIS_BACKEND=gemini`。`src/agent.py`・`src/interactions.py`・`src/prompts.py`のFunction Calling経路と、アプリ側SQL検査・保存表のローカル分析を保持する。[従来アーキテクチャ](docs/architecture.md)の制約はこの経路に適用する。旧経路の指示やツールを現行経路へ自動で混ぜない。

## 履歴・記録・管理

- Cloud StorageにJSONとParquetのZIPを保存する。pickleは使用しない。
- 保存履歴はログインメールを正規化・ハッシュ化した本人の領域で扱う。URLの保存IDは共有権限ではない。
- URLから本人の会話を復元し、失敗したら入力を停止する。保存・削除の世代番号条件を維持して他タブとの競合を防ぐ。
- 会話ごとに入力欄を分離する。古いctxや処理中の重複送信を受け付けない。
- 管理ページは描画時にも`ADMIN_EMAILS`で確認する。`ADMIN_ALLOW_LOCAL`を公開運用へ持ち込まない。
- アプリのログは分析対象データセットと分離する。現行経路では、同じ実行主体のIAMがログ読み取りを許可している場合のアクセス防止は別途必要。
- `UsageLogger.log_*`は記録失敗でチャットを止めず、連続失敗時に記録を停止する。管理者の設定保存経路とは分ける。
- `weekly_limit_usd`は既存列名。意味は月次上限であり、安易に改名しない。
- 月次集計には分析APIのAI費用が未統合。回答ごとの費用表示と自動更新は削除済み。

詳細は[処理と記録](docs/processing-and-records.md)、[管理](docs/admin.md)、[透明性の改善案](docs/analytics-transparency.md)を参照。改善案を実装済み機能として説明しない。
