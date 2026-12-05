# DLL

SKK の次の入力メソッド。打ち方は SKK のまま、変換候補を文脈で選びます。

S と K を QWERTY でひとつ右へずらして DLL。

公式ページ: https://ikegam.github.io/fcitx5-dll/

## しくみ

- 入力と辞書引きは [libskk](https://github.com/ueno/libskk) がこれまでどおり担当します。SKK のキー操作も、SKK 辞書も、`dictionary_list` の形式もそのままです。
- 候補が出たところで、Rust で書いた文字 n-gram モデルが候補を並べ替えます。使う文脈は、カーソルの前の文、送り仮名、カーソルの後ろの数文字です。
- 候補の点数は `log P(候補 | 文脈) − log P(候補) − w·log(1 + 辞書での順位)` です。単語そのものの頻度は辞書の順番（ユーザー辞書の最近使った順を含む）に任せ、文脈がはっきり指すときだけ順番を変えます。
- 確定した文から手元で学習し、`~/.local/share/fcitx5/dll/user.ngram` に保存します。パスワード欄では学習しません。

## 構成

| 場所 | 中身 |
| --- | --- |
| `rust/` | コア（libskk の FFI、n-gram モデル、並べ替え、C API）、`dll-train`、`dll-corpus` |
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

### 日本語版 Wikipedia から作る

Wikipedia の CirrusSearch ダンプには、記事の本文がプレーンテキストで入っています。ダンプ全体は 10GB を超えますが、`dll-corpus` は必要な量を取り出したところで止まるので、全部はダウンロードしません。

```sh
# 1. 最新のダンプの日付を確かめる（例: 20251229）
curl -s https://dumps.wikimedia.org/other/cirrussearch/ | grep -o 'href="[0-9]*/"' | sort | tail -1

# 2. 本文を 400MB 取り出す（回線によって数分から数十分）
DATE=20251229
curl -sL https://dumps.wikimedia.org/other/cirrussearch/$DATE/jawiki-$DATE-cirrussearch-content.json.gz \
  | gzip -dc | dll-corpus --limit 400M > jawiki.txt

# 3. モデルを作る
dll-train -o ~/.local/share/fcitx5/dll/base.ngram jawiki.txt

# 4. fcitx5 を再起動して読み込ませる
fcitx5 -r -d
```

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

## 設定

fcitx5 の設定画面の DLL の項目、または `~/.config/fcitx5/conf/dll.conf` で変えられます。fcitx5-skk の項目に加えて、次があります。

- `Learn`: 確定した文から学習する
- `RankWithoutContext`: 文脈がないときも並べ替える
- `DictionaryOrderWeight`: 辞書の順番の重み（×10）
- `UserModelWeight`: 学習した文の重み
- `ModeInfoDuration`: 入力モードを切り替えたときの表示時間（ミリ秒、0 で表示しない）

## ライセンス

GPL-3.0-or-later。fcitx5 のアドオン部分は [fcitx5-skk](https://github.com/fcitx/fcitx5-skk) をもとにしています。
