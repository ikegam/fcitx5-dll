# DLL

SKK の次の入力メソッド。打ち方は SKK のまま、変換候補を文脈で選びます。

S と K を QWERTY でひとつ右へずらして DLL。

公式ページ: https://ikegam.github.io/fcitx5-dll/

## しくみ

- 入力と辞書引きは [libskk](https://github.com/ueno/libskk) がこれまでどおり担当します。SKK のキー操作も、SKK 辞書も、`dictionary_list` の形式もそのままです。
- 候補が出たところで、Rust で書いた文字 n-gram モデルが候補を並べ替えます。使う文脈は、カーソルの前の文、送り仮名、カーソルの後ろの数文字です。
- 候補の点数は `文脈とのつながり + 0.25 × 語の頻度 + キャッシュ − log(1 + 辞書での順位)` です。
  - 文脈とのつながり: 文脈があるときとないときの、候補の尤度の差です。文脈に食い込む長い履歴ほど、ひとつ短い履歴の見積もりへ平滑化して重ねます。数回しか現れない並びはほとんど効かず、よく現れる文脈なのに一度も続かない並び（「で射」はあるが「で射れ」はない）は不利になります。文脈に食い込む履歴をモデルが一度も見ていなければちょうど 0 で、辞書の順番が残ります。
  - 語の頻度: Mozc の辞書の単語コストから見積もります（表がなければ文字モデルから）。送り仮名のある語は、語幹と打ち始めた送り仮名で引きます。たとえば「決ま」は「決まる」「決まり」などの活用形のうちいちばん安いコストになります。
  - キャッシュ: 最近打った語は、また打たれやすいと見ます。アプリをまたいで最近の約 1000 字（DLL で確定した文と、直接入力した文字。BackSpace で消した分は除く）に候補が出ていれば、一般の頻度では不利にせず、出た回数に応じて少し上げます。履歴はメモリの中だけにあり、ディスクには書きません。パスワード欄の入力は覚えません。
  - 辞書での順位: SKK 辞書の順番で、ユーザー辞書の最近使った順を含みます。
- ニューラルネットは使いません。数えた統計と辞書だけで決まります。
- 確定した文から手元で学習し、`~/.local/share/fcitx5/dll/user.ngram` に保存します。学習するのは、次の変換か確定まで残っていた文だけです。確定してすぐ BackSpace で消した誤変換は学習しません。パスワード欄では学習しません。

## 構成

| 場所 | 中身 |
| --- | --- |
| `rust/` | コア（libskk の FFI、n-gram モデル、並べ替え、C API）、`dll-train`、`dll-corpus`、`dll-words` |
| `src/` | fcitx5 のアドオン。fcitx5 とコアをつなぐ薄い C++ の層（fcitx5-skk が土台） |
| `test/` | fcitx5 のテストフロントエンドを使った結合テスト |
| `docs/` | 公式ページ（GitHub Pages） |

## ビルドと導入

必要なもの: fcitx5 5.1.12 以降（開発用ヘッダー）、libskk、SKK-JISYO.L、Rust（cargo）、CMake、C++ コンパイラー、gettext

```sh
cmake -B build -DCMAKE_INSTALL_PREFIX=/usr
cmake --build build
sudo cmake --install build
```

fcitx5 の設定で入力メソッド「DLL」を追加してください。

テスト:

```sh
cd build && ctest --output-on-failure
```

## ベースモデル

ベースモデルは、一般的な日本語の文章から数えた文字 n-gram です。置いておくと、使い始めから文脈が効きます。置かなくても動き、確定した文から少しずつ学習します。

モデルは DLL に同梱していません。自分で作って `~/.local/share/fcitx5/dll/base.ngram` に置いてください（全ユーザー向けなら `/usr/share/fcitx5/dll/base.ngram`）。

### 日本語版 Wikipedia の「秀逸な記事」「良質な記事」から作る

査読を経たよく書かれた記事（約2,650本）だけを使います。題名の一覧は API から取り（リクエスト数回）、本文は CirrusSearch ダンプから題名で抜き出します。ダンプは 10GB を超え、全体を読むので、回線によって1〜2時間かかります。記事本文を API で大量に取るのは、Wikimedia のレート制限に当たるのでやめてください。

```sh
# 1. 題名の一覧を取る
dll-corpus --list-titles --category 秀逸な記事 --category 良質な記事 > titles.txt

# 2. 最新のダンプの日付を確かめる（例: 20251229）
curl -s https://dumps.wikimedia.org/other/cirrussearch/ | grep -o 'href="[0-9]*/"' | sort | tail -1

# 3. ダンプから本文を抜き出す
DATE=20251229
curl -sL https://dumps.wikimedia.org/other/cirrussearch/$DATE/jawiki-$DATE-cirrussearch-content.json.gz \
  | gzip -dc | dll-corpus --titles titles.txt > corpus.txt

# 4. 文字モデルを作る
dll-train -o ~/.local/share/fcitx5/dll/base.ngram corpus.txt
```

全記事から手早く作るなら、`--titles` を付けずに `--limit 400M` で先頭から取り出すこともできます。

### Mozc の単語コスト

候補そのものがどれだけ使われる語かは、Mozc のオープンソース辞書（IPAdic 由来、BSD 系のライセンス）の単語コストで見積もります。

```sh
git clone --depth 1 https://github.com/google/mozc.git
dll-words -o ~/.local/share/fcitx5/dll/words.bin mozc/src/data/dictionary_oss/dictionary*.txt
```

置いたら fcitx5 を再起動します（`fcitx5 -r -d`）。

`dll-train` の主なオプション:

| オプション | 既定値 | 意味 |
| --- | --- | --- |
| `--order N` | 3 | n-gram の長さ（文字数） |
| `--min-count N` | 2 | これより少ない回数しか出てこない n-gram は捨てる |
| `--max-grams N` | 3000000 | モデルに残す n-gram の上限。大きいほど賢く、重くなる |
| `--max-live N` | 30000000 | 数えている途中で持つ n-gram の上限。超えたら稀なものを先に捨ててメモリを抑える |
| `--text` | なし | バイナリではなくテキスト形式で書く（中身を見たいとき） |

既定値で作ると、モデルは数十 MB になり、fcitx5 はそのまま読み込んで二分探索で引きます。学習中は数 GB のメモリを使います。

### ライセンスの注意

Wikipedia の本文は CC BY-SA 4.0 です。作ったモデルを自分で使うだけなら問題ありませんが、配布する場合は、出典の表示と同じライセンスでの提供が必要です。

### 変換を試す

fcitx5 を通さずに、モデルと辞書で変換を試せます。1行に「左の文脈」と「libskk のキー列」をタブ区切りで書きます。

```sh
cd rust
printf '研究\tK i k a n SPC\n' | cargo run --release --example convert -- ~/.local/share/fcitx5/dll/base.ngram
```

3列目に正解を書くと、DLL と辞書順それぞれの初候補の正解数を数えます。左の文脈を `前|後` と書くと、カーソルの後ろの文字も渡せます。`DLL_WORDS` で単語コスト表を、`DLL_EXPLAIN=1` で各候補の点数の内訳を出します。評価用の例は `rust/eval/` にあります。

```sh
DLL_WORDS=~/.local/share/fcitx5/dll/words.bin cargo run --release --example convert -- ~/.local/share/fcitx5/dll/base.ngram < eval/homophones.tsv
```

## 設定

fcitx5 の設定画面の DLL の項目、または `~/.config/fcitx5/conf/dll.conf` で変えられます。fcitx5-skk の項目に加えて、次があります。

- `Learn`: 確定した文から学習する
- `RankWithoutContext`: 文脈がないときも並べ替える
- `DictionaryOrderWeight`: 辞書の順番の重み（×10）
- `UserModelWeight`: 学習した文の重み
- `ModeInfoDuration`: 入力モードを切り替えたときの表示時間（ミリ秒、0 で表示しない）

## ライセンス

GPL-3.0-or-later。fcitx5 のアドオン部分は [fcitx5-skk](https://github.com/fcitx/fcitx5-skk) をもとにしています。
