//! Parser for `dictionary_list`, the same format fcitx5-skk uses:
//!
//! ```text
//! type=file,file=$FCITX_CONFIG_DIR/dll/user.dict,mode=readwrite
//! type=file,file=/usr/share/skk/SKK-JISYO.L,mode=readonly
//! type=server,host=localhost,port=1178
//! ```

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DictSpec {
    File {
        path: PathBuf,
        encoding: String,
    },
    Cdb {
        path: PathBuf,
        encoding: String,
    },
    User {
        path: PathBuf,
        encoding: String,
    },
    Server {
        host: String,
        port: u16,
        encoding: String,
    },
}

/// Where `$FCITX_CONFIG_DIR/` and `$XDG_DATA_DIRS/` point.
pub struct PathEnv<'a> {
    /// The user's fcitx5 data directory, e.g. `~/.local/share/fcitx5`.
    pub fcitx_config_dir: &'a Path,
    /// Data directories searched for `$XDG_DATA_DIRS/` paths.
    pub xdg_data_dirs: Vec<PathBuf>,
}

impl PathEnv<'_> {
    fn expand(&self, path: &str) -> PathBuf {
        if let Some(rest) = path.strip_prefix("$FCITX_CONFIG_DIR/") {
            return self.fcitx_config_dir.join(rest);
        }
        if let Some(rest) = path.strip_prefix("$XDG_DATA_DIRS/") {
            return self
                .xdg_data_dirs
                .iter()
                .map(|d| d.join(rest))
                .find(|p| p.exists())
                .unwrap_or_else(|| PathBuf::from(rest));
        }
        PathBuf::from(path)
    }
}

pub fn xdg_data_dirs() -> Vec<PathBuf> {
    let dirs = std::env::var("XDG_DATA_DIRS")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "/usr/local/share:/usr/share".into());
    dirs.split(':')
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect()
}

pub fn parse(text: &str, env: &PathEnv<'_>) -> Vec<DictSpec> {
    text.lines()
        .filter_map(|line| parse_line(line.trim(), env))
        .collect()
}

fn parse_line(line: &str, env: &PathEnv<'_>) -> Option<DictSpec> {
    let (mut kind, mut file, mut mode, mut host, mut port, mut encoding) =
        (None, None, None, None, None, None);
    for token in line.split(',') {
        let Some((k, v)) = token.split_once('=') else {
            continue;
        };
        match k {
            "type" => kind = Some(v),
            "file" => file = Some(v),
            "mode" => mode = Some(v),
            "host" => host = Some(v),
            "port" => port = Some(v),
            "encoding" => encoding = Some(v),
            _ => {}
        }
    }
    let encoding = encoding
        .filter(|e| !e.is_empty())
        .unwrap_or("EUC-JP")
        .to_string();
    match kind? {
        "file" => {
            let raw = file.filter(|f| !f.is_empty())?;
            let path = env.expand(raw);
            match mode? {
                "readonly" if raw.ends_with(".cdb") => Some(DictSpec::Cdb { path, encoding }),
                "readonly" => Some(DictSpec::File { path, encoding }),
                "readwrite" => Some(DictSpec::User { path, encoding }),
                _ => None,
            }
        }
        "server" => {
            let host = host
                .filter(|h| !h.is_empty())
                .unwrap_or("localhost")
                .to_string();
            let port = match port.filter(|p| !p.is_empty()) {
                Some(p) => p.parse::<u16>().ok().filter(|&p| p != 0)?,
                None => 1178,
            };
            Some(DictSpec::Server {
                host,
                port,
                encoding,
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fcitx5_skk_format() {
        let cfg = Path::new("/home/u/.local/share/fcitx5");
        let env = PathEnv {
            fcitx_config_dir: cfg,
            xdg_data_dirs: vec![],
        };
        let text = "type=file,file=$FCITX_CONFIG_DIR/dll/user.dict,mode=readwrite\n\
                    type=file,file=/usr/share/skk/SKK-JISYO.L,mode=readonly\n\
                    type=file,file=/x/SKK-JISYO.L.cdb,mode=readonly,encoding=UTF-8\n\
                    type=server,host=,port=\n\
                    type=server,port=99999\n\
                    type=file,file=/no/mode\n\
                    garbage\n";
        assert_eq!(
            parse(text, &env),
            vec![
                DictSpec::User {
                    path: cfg.join("dll/user.dict"),
                    encoding: "EUC-JP".into()
                },
                DictSpec::File {
                    path: "/usr/share/skk/SKK-JISYO.L".into(),
                    encoding: "EUC-JP".into()
                },
                DictSpec::Cdb {
                    path: "/x/SKK-JISYO.L.cdb".into(),
                    encoding: "UTF-8".into()
                },
                DictSpec::Server {
                    host: "localhost".into(),
                    port: 1178,
                    encoding: "EUC-JP".into()
                },
            ]
        );
    }
}
