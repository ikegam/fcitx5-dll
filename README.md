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
| `rust/` | コア（libskk の FFI、n-gram モデル、並べ替え、C API）と `dll-train` |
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

日本語のテキストからベースモデルを作って置くと、使い始めから文脈が効きます。置かなくても、確定した文から少しずつ学習します。

```sh
dll-train -o ~/.local/share/fcitx5/dll/base.ngram corpus.txt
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
