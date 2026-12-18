//! Built-in CJK paleographic variant-alias equivalence table for calibration & rank lookup.
//!
//! Resolves traditional, orthodox Kangxi/CODH, paleographic, and simplified character variants
//! (e.g. `為↔爲↔为`, `舉↔擧↔举`, `寶↔寳↔宝`, `德↔悳`, `眞↔真`) so `--expected` rank checks never
//! miss a corpus entry encoded under a distinct Unicode variant codepoint.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// Equivalence groups of CJK paleographic / traditional / orthodox / simplified variants.
pub const VARIANT_GROUPS: &[&str] = &[
    "為爲为",
    "雞鷄鶏鸡",
    "舉擧举",
    "寶寳宝",
    "德悳惪",
    "作乍",
    "鼎鼑",
    "冉冄",
    "彝彞彜",
    "尊罇",
    "眞真",
    "眾衆众",
    "群羣",
    "峰峯",
    "裡裏",
    "高髙",
    "長长",
    "樂乐",
    "學学",
    "覺觉",
    "與与",
    "興兴",
    "譽誉",
    "營营",
    "瑩莹",
    "榮荣",
    "國囯国",
    "龍龙",
    "龜亀龟",
    "齊斉齐",
    "齋斋",
    "獻献",
    "壽寿",
    "臺台",
    "萬万",
    "華华",
    "義义",
    "養养",
    "聖圣",
    "賢贤",
    "豐豊丰",
    "禮礼",
    "靈霊灵",
    "鑄铸",
    "鐘钟",
    "鑑鉴",
    "廣广",
    "慶庆",
    "慮虑",
    "虛虚",
    "衛卫",
    "嚴严",
    "饗飨",
    "鄉乡",
    "雙双",
    "雜杂",
    "歸帰归",
    "無无",
    "書书",
    "會会",
    "來来",
    "歲岁",
    "時时",
    "師师",
    "孫孙",
    "從从",
    "聽聴听",
    "聲声",
    "聯联",
    "聰聪",
    "職职",
    "監监",
    "臨临",
    "覽览",
    "鹽盐",
    "實实",
    "寬宽",
    "寵宠",
    "寧宁",
    "寫写",
    "審审",
    "爾尔",
    "當当",
    "畫画",
    "異异",
    "離离",
    "積积",
    "稱称",
    "窮穷",
    "筆笔",
    "簡简",
    "類类",
    "經经",
    "統统",
    "繼继",
    "維维",
    "編编",
    "羅罗",
    "藝芸艺",
    "節节",
    "範范",
    "藥药",
    "葉叶",
    "獲获",
    "號号",
    "蟲虫",
    "雖虽",
    "蠻蛮",
    "見见",
    "觀观",
    "規规",
    "視视",
    "親亲",
    "記记",
    "論论",
    "設设",
    "證证",
    "識识",
    "詩诗",
    "誠诚",
    "語语",
    "說说",
    "請请",
    "諸诸",
    "讀读",
    "謹谨",
    "謙谦",
    "貝贝",
    "貞贞",
    "財财",
    "貴贵",
    "資资",
    "賞赏",
    "賜赐",
    "贈赠",
    "贊赞",
    "趙赵",
    "車车",
    "軍军",
    "輝辉",
    "辭辞",
    "農农",
    "運运",
    "達达",
    "進进",
    "遠远",
    "違违",
    "連连",
    "選选",
    "適适",
    "遺遗",
    "還还",
    "邊边",
    "鄭郑",
    "鬱郁",
    "釋释",
    "銅铜",
    "銘铭",
    "銀银",
    "錦锦",
    "錫锡",
    "錢钱",
    "鐵铁",
    "鎮镇",
    "鏡镜",
    "鑿凿",
    "門门",
    "問问",
    "閒闲",
    "間间",
    "聞闻",
    "閣阁",
    "關関关",
    "陽阳",
    "陰阴",
    "陸陆",
    "陳陈",
    "隨随",
    "隱隐",
    "難难",
    "雲云",
    "電电",
    "靜静",
    "韋韦",
    "韻韵",
    "順顺",
    "顧顾",
    "領领",
    "題题",
    "願愿",
    "風风",
    "飛飞",
    "飯饭",
    "飲饮",
    "館馆",
    "餘余",
    "馬马",
    "魚鱼",
    "魯鲁",
    "鮮鲜",
    "鳥鸟",
    "鳴鸣",
    "鴻鸿",
    "鶴鹤",
    "麥麦",
    "黃黄",
    "齒齿",
    "齡龄",
    "鳳凤",
    "體体",
    "變变",
    "絲丝",
    "壺壶",
    "對对",
    "尋寻",
    "盡尽",
    "屬属",
    "嶽岳",
    "幣币",
    "帥帅",
    "帶带",
    "應应",
    "廟庙",
    "廢废",
    "開开",
    "棄弃",
    "張张",
    "彌弥",
    "彎弯",
    "強强",
    "錄录",
    "徵征",
    "愛爱",
    "憲宪",
    "總总",
    "戰战",
    "執执",
    "報报",
    "擇择",
    "據据",
    "損损",
    "換换",
    "敵敌",
    "數数",
    "斷断",
    "顯显",
    "晉晋",
    "權权",
    "條条",
    "楊杨",
    "極极",
    "樹树",
    "樣样",
    "檢检",
    "樓楼",
    "標标",
    "氣气",
    "漢汉",
    "澤泽",
    "濟济",
    "滿满",
    "淵渊",
    "潔洁",
    "點点",
    "熱热",
    "爐炉",
    "燒烧",
    "煥焕",
    "燦灿",
    "燈灯",
    "獨独",
    "環环",
    "現现",
    "產产",
    "發发",
    "盤盘",
    "磚砖",
    "硯砚",
    "確确",
    "祿禄",
    "種种",
    "穩稳",
    "窯窑",
    "豎竖",
    "競竞",
    "築筑",
    "籌筹",
    "糧粮",
    "紙纸",
    "線线",
    "純纯",
    "終终",
    "結结",
    "繪绘",
    "絕绝",
    "綠绿",
    "勝胜",
    "膠胶",
    "腦脑",
    "腳脚",
    "騰腾",
    "艱艰",
    "蘭兰",
    "蓮莲",
    "蘇苏",
    "莊庄",
    "蓋盖",
    "虜虏",
    "處处",
    "裝装",
    "補补",
    "衡",
];

/// Return all variant aliases equivalent to `ch` (always including `ch` itself).
pub fn variant_aliases(ch: char) -> Vec<char> {
    let mut out = vec![ch];
    for &group in VARIANT_GROUPS {
        if group.contains(ch) {
            for c in group.chars() {
                if !out.contains(&c) {
                    out.push(c);
                }
            }
        }
    }
    out
}

/// Return `true` if `a` and `b` are identical or belong to the same paleographic variant group.
#[inline]
pub fn chars_equivalent(a: char, b: char) -> bool {
    if a == b {
        return true;
    }
    for &group in VARIANT_GROUPS {
        if group.contains(a) && group.contains(b) {
            return true;
        }
    }
    false
}

fn canonical_cp_map() -> &'static HashMap<u32, u32> {
    static MAP: OnceLock<HashMap<u32, u32>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = HashMap::new();
        for &group in VARIANT_GROUPS {
            let mut chars = group.chars();
            if let Some(first) = chars.next() {
                let first_cp = first as u32;
                map.entry(first_cp).or_insert(first_cp);
                for c in chars {
                    map.entry(c as u32).or_insert(first_cp);
                }
            }
        }
        map
    })
}

/// Return the canonical Unicode scalar codepoint (`u32`) for `cp`'s orthographic variant group
/// in [`VARIANT_GROUPS`] (the first codepoint of its group), or `cp` unchanged if not in any group.
#[inline]
pub fn canonical_variant_codepoint(cp: u32) -> u32 {
    canonical_cp_map().get(&cp).copied().unwrap_or(cp)
}

/// Return a deterministic canonical representative character for `ch`'s variant group
/// (or `ch` itself if not in any group).
#[inline]
pub fn canonical_variant(ch: char) -> char {
    char::from_u32(canonical_variant_codepoint(ch as u32)).unwrap_or(ch)
}

/// Expand an ordered list of CJK characters with all orthographic/Kangxi/traditional/simplified
/// variants in [`VARIANT_GROUPS`], preserving deterministic order without duplicates.
pub fn expand_variants_ordered(chars: &[char]) -> Vec<char> {
    let mut seen: HashSet<char> = HashSet::with_capacity(chars.len() * 2);
    let mut out: Vec<char> = Vec::with_capacity(chars.len() * 2);
    for &ch in chars {
        if seen.insert(ch) {
            out.push(ch);
        }
        for alias in variant_aliases(ch) {
            if seen.insert(alias) {
                out.push(alias);
            }
        }
    }
    out
}

/// Expand a set of CJK characters with all variants in [`VARIANT_GROUPS`].
pub fn expand_variant_set(pool: &HashSet<char>) -> HashSet<char> {
    let mut out: HashSet<char> = HashSet::with_capacity(pool.len() * 2);
    for &ch in pool {
        out.insert(ch);
        for alias in variant_aliases(ch) {
            out.insert(alias);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_paleographic_variant_equivalence() {
        assert!(chars_equivalent('為', '爲'));
        assert!(chars_equivalent('爲', '为'));
        assert!(chars_equivalent('為', '为'));
        assert!(chars_equivalent('雞', '鷄'));
        assert!(chars_equivalent('雞', '鶏'));
        assert!(chars_equivalent('舉', '擧'));
        assert!(chars_equivalent('寶', '寳'));
        assert!(chars_equivalent('寶', '宝'));
        assert!(chars_equivalent('德', '悳'));
        assert!(chars_equivalent('德', '惪'));
        assert!(chars_equivalent('作', '乍'));
        assert!(chars_equivalent('鼎', '鼑'));
        assert!(chars_equivalent('冉', '冄'));
        assert!(chars_equivalent('彝', '彞'));
        assert!(chars_equivalent('彝', '彜'));
        assert!(chars_equivalent('尊', '罇'));
        assert!(chars_equivalent('眞', '真'));
        assert!(chars_equivalent('眾', '衆'));
        assert!(chars_equivalent('群', '羣'));
        assert!(chars_equivalent('峰', '峯'));
        assert!(chars_equivalent('裡', '裏'));
        assert!(chars_equivalent('高', '髙'));
        assert!(chars_equivalent('關', '関'));
        assert!(chars_equivalent('龜', '亀'));
        assert!(chars_equivalent('齊', '斉'));
        assert!(chars_equivalent('長', '长'));
        assert!(chars_equivalent('衡', '衡'));
        assert!(!chars_equivalent('為', '富'));

        let aliases = variant_aliases('為');
        assert!(aliases.contains(&'為'));
        assert!(aliases.contains(&'爲'));
        assert!(aliases.contains(&'为'));
        assert_eq!(canonical_variant('爲'), '為');
        assert_eq!(canonical_variant('宝'), '寶');
    }

    #[test]
    fn test_expand_variants_ordered_and_set() {
        let input = vec!['為', '寶', '鼎', '木'];
        let expanded = expand_variants_ordered(&input);
        assert!(expanded.contains(&'為'));
        assert!(expanded.contains(&'爲'));
        assert!(expanded.contains(&'为'));
        assert!(expanded.contains(&'寶'));
        assert!(expanded.contains(&'寳'));
        assert!(expanded.contains(&'宝'));
        assert!(expanded.contains(&'鼎'));
        assert!(expanded.contains(&'鼑'));
        assert!(expanded.contains(&'木'));
        assert_eq!(expanded.len(), 9);
        // No duplicates
        let uniq: HashSet<char> = expanded.iter().copied().collect();
        assert_eq!(uniq.len(), expanded.len());

        let set_in: HashSet<char> = ['雞', '德'].into_iter().collect();
        let set_out = expand_variant_set(&set_in);
        for expected in ['雞', '鷄', '鶏', '鸡', '德', '悳', '惪'] {
            assert!(set_out.contains(&expected), "missing {expected}");
        }
    }

    #[test]
    fn test_canonical_variant_codepoint() {
        // Every member of each orthographic variant group maps to the first canonical codepoint
        assert_eq!(canonical_variant_codepoint('寶' as u32), '寶' as u32);
        assert_eq!(canonical_variant_codepoint('寳' as u32), '寶' as u32);
        assert_eq!(canonical_variant_codepoint('宝' as u32), '寶' as u32);

        assert_eq!(canonical_variant_codepoint('為' as u32), '為' as u32);
        assert_eq!(canonical_variant_codepoint('爲' as u32), '為' as u32);
        assert_eq!(canonical_variant_codepoint('为' as u32), '為' as u32);

        assert_eq!(canonical_variant_codepoint('作' as u32), '作' as u32);
        assert_eq!(canonical_variant_codepoint('乍' as u32), '作' as u32);

        assert_eq!(canonical_variant_codepoint('舉' as u32), '舉' as u32);
        assert_eq!(canonical_variant_codepoint('擧' as u32), '舉' as u32);
        assert_eq!(canonical_variant_codepoint('举' as u32), '舉' as u32);

        assert_eq!(canonical_variant_codepoint('雞' as u32), '雞' as u32);
        assert_eq!(canonical_variant_codepoint('鷄' as u32), '雞' as u32);
        assert_eq!(canonical_variant_codepoint('鶏' as u32), '雞' as u32);
        assert_eq!(canonical_variant_codepoint('鸡' as u32), '雞' as u32);

        assert_eq!(canonical_variant_codepoint('德' as u32), '德' as u32);
        assert_eq!(canonical_variant_codepoint('悳' as u32), '德' as u32);
        assert_eq!(canonical_variant_codepoint('惪' as u32), '德' as u32);

        // Characters not in VARIANT_GROUPS return their codepoint unchanged
        assert_eq!(canonical_variant_codepoint('木' as u32), '木' as u32);
        assert_eq!(canonical_variant_codepoint('田' as u32), '田' as u32);
        assert_eq!(canonical_variant_codepoint(0x1F600), 0x1F600);
    }
}
