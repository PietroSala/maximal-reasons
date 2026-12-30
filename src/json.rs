//! A small reader of JSON, enough for the instances. A number is an integer: no floating-point
//! number enters the program.

#[derive(Clone, PartialEq, Debug)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i128),
    Str(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn parse(text: &str) -> Result<Json, String> {
        let mut reader = Reader { bytes: text.as_bytes(), at: 0 };
        let value = reader.value()?;
        reader.spaces();
        if reader.at < reader.bytes.len() {
            return Err(reader.error("text after the value"));
        }
        Ok(value)
    }

    /// The value of a key of an object.
    pub fn field(&self, key: &str) -> Result<&Json, String> {
        match self {
            Json::Object(pairs) => pairs
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
                .ok_or_else(|| format!("the key \"{key}\" is missing")),
            _ => Err(format!("an object with the key \"{key}\" was expected")),
        }
    }

    pub fn has(&self, key: &str) -> bool {
        self.field(key).is_ok()
    }

    pub fn array(&self) -> Result<&[Json], String> {
        match self {
            Json::Array(items) => Ok(items),
            _ => Err("an array was expected".to_string()),
        }
    }

    /// An integer of up to 128 bits: those of the leaves.
    pub fn wide(&self) -> Result<i128, String> {
        match self {
            Json::Int(n) => Ok(*n),
            _ => Err("an integer was expected".to_string()),
        }
    }

    pub fn int(&self) -> Result<i64, String> {
        match self {
            Json::Int(n) => {
                i64::try_from(*n).map_err(|_| format!("the integer {n} is beyond 64 bits"))
            }
            _ => Err("an integer was expected".to_string()),
        }
    }

    /// An integer that is not negative.
    pub fn index(&self) -> Result<usize, String> {
        usize::try_from(self.int()?).map_err(|_| "an integer from 0 was expected".to_string())
    }

    pub fn string(&self) -> Result<&str, String> {
        match self {
            Json::Str(s) => Ok(s),
            _ => Err("a string was expected".to_string()),
        }
    }
}

/// A string written as JSON.
pub fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn error(&self, what: &str) -> String {
        format!("JSON: {what} at byte {}", self.at)
    }

    fn spaces(&mut self) {
        while self.at < self.bytes.len() && b" \t\r\n".contains(&self.bytes[self.at]) {
            self.at += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn expect(&mut self, word: &str) -> Result<(), String> {
        if self.bytes[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(())
        } else {
            Err(self.error(&format!("\"{word}\" was expected")))
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        self.spaces();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.expect("true").map(|_| Json::Bool(true)),
            Some(b'f') => self.expect("false").map(|_| Json::Bool(false)),
            Some(b'n') => self.expect("null").map(|_| Json::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.integer(),
            _ => Err(self.error("a value was expected")),
        }
    }

    fn object(&mut self) -> Result<Json, String> {
        self.at += 1;
        let mut pairs = Vec::new();
        self.spaces();
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Ok(Json::Object(pairs));
        }
        loop {
            self.spaces();
            if self.peek() != Some(b'"') {
                return Err(self.error("a key was expected"));
            }
            let key = self.string()?;
            self.spaces();
            self.expect(":")?;
            pairs.push((key, self.value()?));
            self.spaces();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    return Ok(Json::Object(pairs));
                }
                _ => return Err(self.error("\",\" or \"}\" was expected")),
            }
        }
    }

    fn array(&mut self) -> Result<Json, String> {
        self.at += 1;
        let mut items = Vec::new();
        self.spaces();
        if self.peek() == Some(b']') {
            self.at += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.spaces();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b']') => {
                    self.at += 1;
                    return Ok(Json::Array(items));
                }
                _ => return Err(self.error("\",\" or \"]\" was expected")),
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.at += 1;
        let mut out = Vec::new();
        loop {
            let Some(byte) = self.peek() else {
                return Err(self.error("the string does not end"));
            };
            self.at += 1;
            match byte {
                b'"' => break,
                b'\\' => {
                    let Some(escape) = self.peek() else {
                        return Err(self.error("the string does not end"));
                    };
                    self.at += 1;
                    let c = match escape {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hex = self.bytes.get(self.at..self.at + 4);
                            let code = hex
                                .and_then(|h| std::str::from_utf8(h).ok())
                                .and_then(|h| u32::from_str_radix(h, 16).ok())
                                .and_then(char::from_u32);
                            let Some(c) = code else {
                                return Err(self.error("an escape \\u that is not read here"));
                            };
                            self.at += 4;
                            c
                        }
                        _ => return Err(self.error("an unknown escape")),
                    };
                    out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                }
                byte => out.push(byte),
            }
        }
        String::from_utf8(out).map_err(|_| self.error("the string is not UTF-8"))
    }

    fn integer(&mut self) -> Result<Json, String> {
        let start = self.at;
        if self.peek() == Some(b'-') {
            self.at += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
        if matches!(self.peek(), Some(b'.') | Some(b'e') | Some(b'E')) {
            return Err(self.error("a number that is not an integer"));
        }
        let digits = std::str::from_utf8(&self.bytes[start..self.at]).unwrap();
        if digits.is_empty() || digits == "-" {
            return Err(self.error("an integer was expected"));
        }
        // Digits that are not read as an integer are an integer too large for 128 bits.
        let too_large = || self.error(&format!("the integer {digits} is beyond 128 bits"));
        digits.parse().map(Json::Int).map_err(|_| too_large())
    }
}

#[cfg(test)]
mod tests {
    use super::{quote, Json};

    #[test]
    fn reads_what_the_instances_use() {
        let json =
            Json::parse(r#" {"id":"a\"b\u00e8","n":[1,-2,[]],"t":true,"x":null,"o":{}} "#).unwrap();
        assert_eq!(json.field("id").unwrap().string().unwrap(), "a\"b\u{e8}");
        let n = json.field("n").unwrap().array().unwrap();
        assert_eq!(n[0].index().unwrap(), 1);
        assert_eq!(n[1].int().unwrap(), -2);
        assert!(n[1].index().is_err());
        assert_eq!(n[2], Json::Array(vec![]));
        assert_eq!(json.field("t").unwrap(), &Json::Bool(true));
        assert_eq!(json.field("x").unwrap(), &Json::Null);
        assert!(json.has("o") && !json.has("missing"));
    }

    #[test]
    fn refuses_what_is_not_json_or_not_an_integer() {
        for text in ["", "{", "[1,]", "{\"a\" 1}", "1.5", "1e3", "\"abc", "[1] 2", "tru"] {
            assert!(Json::parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn writes_strings() {
        assert_eq!(quote("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000a\"");
        assert_eq!(Json::parse(&quote("a\"b\\c\n")).unwrap(), Json::Str("a\"b\\c\n".to_string()));
    }
}
