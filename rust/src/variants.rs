//! Built-in CJK paleographic variant-alias equivalence table for calibration & rank lookup.
//!
//! Resolves traditional, orthodox Kangxi/CODH, paleographic, and simplified character variants
//! (e.g. `為↔爲↔为`, `舉↔擧↔举`, `寶↔寳↔宝`, `德↔悳`, `眞↔真`) so `--expected` rank checks never
//! miss a corpus entry encoded under a distinct Unicode variant codepoint.

/// Equivalence groups of CJK paleographic / traditional / orthodox / simplified variants.
pub const VARIANT_GROUPS: &[&str] = &[
    "為爲为",
    "舉擧举",
    "寶寳宝",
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
    "德悳",
    "眞真",
    "國国",
    "龍龙",
    "龜龟",
    "齊齐",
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
    "豐丰",
    "禮礼",
    "靈灵",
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
    "歸归",
    "無无",
    "書书",
    "會会",
    "來来",
    "歲岁",
    "時时",
    "師师",
    "孫孙",
    "從从",
    "聽听",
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
    "眾众",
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
    "藝艺",
    "節节",
    "範范",
    "藥药",
    "獲获",
    "號号",
    "蟲虫",
    "雖虽",
    "蠻蛮",
    "見见",
    "觀观",
    "規规",
    "視视",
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
    "贊赞",
    "車车",
    "輝辉",
    "辭辞",
    "農农",
    "達达",
    "進进",
    "遠远",
    "違违",
    "連连",
    "選选",
    "遺遗",
    "鄭郑",
    "鬱郁",
    "釋释",
    "銅铜",
    "銘铭",
    "銀银",
    "錦锦",
    "錫锡",
    "鎮镇",
    "鏡镜",
    "門门",
    "問问",
    "閒闲",
    "間间",
    "聞闻",
    "閣阁",
    "陽阳",
    "陰阴",
    "陸陆",
    "陳陈",
    "隨随",
    "隱隐",
    "難难",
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

/// Return a deterministic canonical representative character for `ch`'s variant group
/// (or `ch` itself if not in any group).
#[inline]
pub fn canonical_variant(ch: char) -> char {
    for &group in VARIANT_GROUPS {
        if group.contains(ch) {
            if let Some(first) = group.chars().next() {
                return first;
            }
        }
    }
    ch
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_paleographic_variant_equivalence() {
        assert!(chars_equivalent('為', '爲'));
        assert!(chars_equivalent('爲', '为'));
        assert!(chars_equivalent('為', '为'));
        assert!(chars_equivalent('舉', '擧'));
        assert!(chars_equivalent('寶', '寳'));
        assert!(chars_equivalent('寶', '宝'));
        assert!(chars_equivalent('德', '悳'));
        assert!(chars_equivalent('眞', '真'));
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
}
