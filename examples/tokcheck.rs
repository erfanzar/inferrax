//! Load a tokenizer.json with the same tokenizers crate inferrax uses; read a
//! JSON array of strings from stdin, print one id-array per line.
use std::io::Read;
use tokenizers::Tokenizer;

fn main() -> Result<(), String> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: tokcheck TOKENIZER_JSON < corpus.json")?;
    let tok = Tokenizer::from_file(&path).map_err(|e| e.to_string())?;
    let mut buf = String::new();
    std::io::stdin()
        .read_to_string(&mut buf)
        .map_err(|e| e.to_string())?;
    let corpus: Vec<String> = serde_json::from_str(&buf).map_err(|e| e.to_string())?;
    for text in corpus {
        let enc = tok.encode(text.as_str(), false).map_err(|e| e.to_string())?;
        println!("{}", serde_json::to_string(&enc.get_ids()).unwrap());
    }
    Ok(())
}