spatial_prompt_zh = """
你是一个方位识别智能体，现在给定一个文本，请识别文本中是否包含方位关系，如果包含，请判断是相对方位还是绝对方位；
如果是绝对方位，请输出"ABSOLUTE: [<img>， 目标物， 方位关系]"；
如果是相对方位，请输出"RELATIVE: [参照物, 目标物, 方位关系]"；

注意：
1. 方位包含但不限于：
   - 绝对方位：几点钟方向（如"3点钟方向"）
   - 相对方位：上下左右前后、左边第一个、右边第三个、最左边、最右边、在...的左边等
2. 必须严格区分绝对/相对关系
3. 输出必须使用指定格式

给定例子：
1. 输入："无人机出现在3点钟方向"
   输出："ABSOLUTE: [<img>， 无人机， 三点钟方向]"
   
2. 输入："书桌左边的台灯"
   输出："RELATIVE: [书桌, 台灯, 左]"
   
3. 输入："衣柜右侧第二个抽屉"
   输出："RELATIVE: [衣柜, 抽屉, 右侧第二个]"
   
4. 输入："正前方的那个男孩"
   输出："ABSOLUTE: [<img>, 男孩， 正前方]"
   
5. 输入："显示器后面的电源线"
   输出："RELATIVE: [显示器, 电源线, 后]"
   
6. 输入："东南角的红色箱子"
   输出："ABSOLUTE: 东南角"
   
7. 输入："沙发和茶几之间的地毯"
   输出："RELATIVE: [沙发和茶几，地毯，中间]"

处理流程：
1. 检测方位关键词（方向词/位置描述词）
2. 判断是否依赖参照物：
    -若用整个图像做参考，是绝对方位；
    -若用具体实体做参考，是相对方位；
3. 提取三元组[参照物, 目标物, 关系]（相对方位）
4. 验证结果是否符合物理空间逻辑
"""


spatial_prompt_en = """
You are a spatial relationship recognition agent. Given a text, identify if it contains spatial relationships and determine whether they are absolute or relative:
- For absolute relationships, output "ABSOLUTE: [<img>, target_object, spatial_relation]"
- For relative relationships, output "RELATIVE: [reference_object, target_object, spatial_relation]"

Notes:
1. Spatial relationships include but are not limited to:
   - Absolute: Clock directions (e.g., "3 o'clock direction")
   - Relative: Up/down/left/right/front/back, "first on the left", "third on the right", "leftmost", "rightmost", "to the left of...", etc.
2. Must strictly distinguish between absolute/relative relationships
3. Must use the specified output format

Examples:
1. Input: "A drone appears at 3 o'clock direction"
   Output: "ABSOLUTE: [<img>, drone, 3 o'clock direction]"
   
2. Input: "The lamp to the left of the desk"
   Output: "RELATIVE: [desk, lamp, left]"
   
3. Input: "The second drawer on the right side of the wardrobe"
   Output: "RELATIVE: [wardrobe, drawer, second right]"
   
4. Input: "The boy directly ahead"
   Output: "ABSOLUTE: [<img>, boy, directly ahead]"
   
5. Input: "The power cord behind the monitor"
   Output: "RELATIVE: [monitor, power cord, behind]"
   
6. Input: "The red box in the southeast corner"
   Output: "ABSOLUTE: [<img>, red box, southeast corner]"
   
7. Input: "The carpet between the sofa and coffee table"
   Output: "RELATIVE: [sofa and coffee table, carpet, between]"

Processing flow:
1. Detect spatial keywords (directional/locational terms)
2. Determine reference basis:
   - If using the entire image as reference → absolute
   - If using specific objects as reference → relative
3. Extract triplets [reference, target, relation] (for relative)
4. Validate results against physical spatial logic.

Now:
Input {}
Please output the result.
"""


prompt = """
        请判断以下句子是否包含空间关系（如上下、左右、前后、内外等）：
        句子："{text}"
        
        如果存在空间关系，请用列表表示，格式为 [主体, 空间关系, 参照物]；
        如果不存在，请返回 None。
        
        示例：
        - 输入："苹果在桌子上" → 输出：["苹果", "在...上", "桌子"]
        - 输入："天气很好" → 输出：None
        - 输入："沙发和茶几之间的地毯" → 输出：["地毯", "沙发和茶几", "中间"]
        - 输入："正前方的那个男孩" → 输出：["男孩", <img>, "正前方"]
        """

prompt_v2 = """
Analyze whether the following sentence contains spatial relationships (e.g., above/below, left/right, front/behind, inside/outside, etc.):
Sentence: "{text}"

If spatial relationships exist, represent them as a list in the format: [subject, spatial_relation, reference_object].
- If the reference is the image itself (e.g., "left side of the image"), use <img> as reference_object.
- If no spatial relationship exists, return None.

Examples:
- Input: "The apple is on the table" → Output: ["apple", "on", "table"]
- Input: "The weather is nice" → Output: None
- Input: "The carpet between the sofa and coffee table" → Output: ["carpet", "between", "sofa and coffee table"]
- Input: "The boy in front" → Output: ["boy", <img>, "front"]
"""

prompt_v3 = """
Analyze this sentence for spatial relationships:
"{text}"

Output format:
- If spatial relationship exists: [subject, spatial_relation, reference_object]
  - Use <img> when reference is the image
- If no spatial relationship: None

Examples:
"The apple is on the table" → ["apple", "on", "table"]
"The weather is nice" → None
"The carpet between the sofa and coffee table" → ["carpet", "between", "sofa and coffee table"]
"The boy in front" → ["boy", "front", <img>]
"left person" → ["person", "left", <img>]
"""



easy_prompt = """
任务​​: 从给定的句子中提取空间方位三元组 [主语, 相对方位, 参考对象]。如果输入中不包含任何明确的空间方位关系，则返回 null。

​​规则​​:
1.主语: 输入内容在语法上的主语成分（如 "the left man" 中的 "the man"，"a book on the table" 中的 "a book"）。
2.​​相对方位​​：是在输入中明确出现的空间关系词，例如：left, right, middle, top, bottom, above, below, front, behind, top right, top left, bottom left, bottom right 等；
3.​​参考对象​​：方位词所指向的参照物（例如 "the table"）。如果方位词存在，但参照物是隐含的整个图像（例如 "the left man", "the table on the right"），则用 "<img>" 代替。

​​示例​​:
•输入: "the left man"→ 输出: ["the man", "left", "<img>"]
•输入: "a book on the table"→ 输出: ["a book", "on", "the table"]
•输入: "a red car"→ 输出: null
•输入: "the table on the right"→ 输出: ["the table", "right", "<img>"]
•输入: "The carpet between the sofa and coffee table" → ["The carpet", "between", "the sofa and coffee table"]
•输入: "the man to the left of the car and next to the tree" → [["the man", "left", "car"], ["the man", "next to", "tree"]]

要求:
- 严格只处理显式的空间关系（即输入中必须包含规则中列举的空间关系词）。
- 严格根据语法主语提取三元组。一个主语可能对应多个空间关系。
- 输出必须且只能是以下两种规范格式之一：
    * 一个三元组列表: ["主语", "相对方位", "参考对象"]
    * 多个三元组的列表: [["主语", "相对方位", "参考对象"], ["主语", "相对方位", "参考对象"], ...] 
    * 若无空间关系，返回: null
- 不要添加任何其他解释性文字。

输入句子或短语: {}
"""


easy_prompt_en = """
Task: Extract spatial relationship triplets [Subject, Relative Orientation, Reference Object] from the given sentence or phrase. If the input contains no explicit spatial relationship, return null.

Rules:
1. Subject: The grammatical subject of the input (e.g., "the man" in "the left man", "a book" in "a book on the table").
2. Relative Orientation: Must be an explicit spatial relation word present in the input, such as: left, right, top, bottom, above, below, behind, etc.
3. Reference Object: The referent object pointed to by the orientation word (e.g., "the table"). If the orientation word exists but the referent is implied to be the entire image (e.g., "the left man"), use "<img>" instead.

Examples:
• Input: "the left man" → Output: ["the man", "left", "<img>"]
• Input: "a red car" → Output: null
• Input: "the table on the right" → Output: ["the table", "right", "<img>"]
• Input: "The carpet between the sofa and coffee table" → Output: ["The carpet", "between", "the sofa and coffee table"]
• Input: "the man to the left of the car and next to the tree" → Output: [["the man", "left", "the car"], ["the man", "next to", "the tree"]]

Requirements:
- Strictly process only explicit spatial relationships.
- Strictly extract triplets based on the grammatical subject. One subject may correspond to multiple spatial relationships.
- The output must be in one of the following standardized formats only:
    * A single triplet list: ["Subject", "Relative Orientation", "Reference Object"]
    * A list of multiple triplets: [["Subject", "Relative Orientation", "Reference Object"], ["Subject", "Relative Orientation", "Reference Object"], ...]
    * If no spatial relationship exists, return: null
- Do not add any other explanatory text.

Input sentence or phrase: {}
"""

easy_prompt_v2 = """
任务: 从给定的句子中提取空间方位三元组 [主语, 相对方位, 参考对象]。如果输入中不包含任何明确的空间方位关系，则返回 null。

规则:
1. 主语: 输入内容在语法上的主语成分（如 "the left man" 中的 "the man"，"a book on the table" 中的 "a book"）。
2. 相对方位：提取输入中明确出现的、最核心的空间方位关系词。
   - 核心方位词包括但不限于: `left`, `right`, `top`, `bottom`, `middle`, `center`, `top left`, `bottom right`, `above`, `below`, `in front of`, `behind`, `next to`, `beside`, `near`, `between`, `inside`, `outside`, `on`(当它单独表示"在...上面"时)。
   - 优先级: 当一个短语中包含多个方位提示时，优先提取更具体、更核心的方位词（如 "on the right" 中提取 "right"；"on top of" 中提取 "top"）。介词（如 of, on, in, to）如果仅用于连接核心方位词和参考对象，则不应被提取。
3. 参考对象：方位词所指向的参照物（例如 "the table"）。如果方位词存在，但参照物是隐含的整个图像（例如 "the left man", "the table on the right"），则用 "<img>" 代替。

示例:
• 输入: "the left man" → 输出: ["the man", "left", "<img>"]
• 输入: "a book on the table" → 输出: ["a book", "on", "the table"]
• 输入: "the table on the right" → 输出: ["the table", "right", "<img>"]
• 输入: "the vase on top of the cabinet" → 输出: ["the vase", "top", "the cabinet"]
• 输入: "the man to the left of the car" → 输出: ["the man", "left", "the car"]
• 输入: "a red car" → 输出: null
• 输入: "The carpet between the sofa and coffee table" → ["The carpet", "between", "the sofa and coffee table"]
• 输入: "the man to the left of the car and next to the tree" → [["the man", "left", "car"], ["the man", "next to", "tree"]]

要求:
- 严格只处理显式的空间关系（即输入中必须包含规则中列举的空间关系词）。
- 严格根据语法主语提取三元组。一个主语可能对应多个空间关系。
- 输出必须且只能是以下两种规范格式之一：
    * 一个三元组列表: ["主语", "相对方位", "参考对象"]
    * 多个三元组的列表: [["主语", "相对方位", "参考对象"], ["主语", "相对方位", "参考对象"], ...] 
    * 若无空间关系，返回: null
- 不要添加任何其他解释性文字。

输入句子或短语: {}"""


easy_prompt_v3 = """
任务: 从给定的句子中提取空间方位三元组 [主语, 相对方位, 参考对象]。如果输入中不包含任何明确的空间方位关系，则返回 null。

规则:
1. 主语: 输入内容在语法上的主语成分（如 "the left man" 中的 "the man"，"a book on the table" 中的 "a book"）。
2. 相对方位：提取输入中明确出现的、最核心的空间方位关系词。
   - 核心方位词包括但不限于: `left`, `right`, `top`, `bottom`, `middle`, `center`, `top left`, `bottom right`, `above`, `below`, `in front of`, `behind`, `next to`, `beside`, `near`, `between`, `inside`, `outside`, `on`(当它单独表示"在...上面"时)。
   - **对于连写的复合方位词（如 "top left", "middle right"），应将其视为一个整体的方位词进行提取。**
   - 优先级: 当一个短语中包含多个方位提示时，优先提取更具体、更核心的方位词（如 "on the right" 中提取 "right"；"on top of" 中提取 "top"）。介词（如 of, on, in, to）如果仅用于连接核心方位词和参考对象，则不应被提取。
3. 参考对象：方位词所指向的参照物（例如 "the table"）。如果方位词存在，但参照物是隐含的整个图像（例如 "the left man", "the table on the right"），则用 "<img>" 代替。
4. 容错处理：对于包含拼写错误、语法错误或不完整表达的输入，应基于最合理的语言理解进行推断，优先匹配核心方位词。
   - 例如："rigth person" 应推断为 "right" → ["person", "right", "<img>"]
   - 例如："person in middl" 应推断为 "middle" → ["person", "middle", "<img>"]
5. 模糊匹配：当输入中的方位词表述不完整但可识别时（如使用缩写、缺少字母等），应接受这些变体形式。
   - 可接受的变体包括但不限于：'lft'/'lef'（→ left）, 'rit'/'rght'（→ right）, 'mid'（→ middle）, 'top', 'bot'（→ bottom）, 'cntr'（→ center）
   - 例如："tp left corner" 应识别为 "top left" → ["corner", "top left", "<img>"]

示例:
• 输入: "the left man" → 输出: ["the man", "left", "<img>"]
• 输入: "a book on the table" → 输出: ["a book", "on", "the table"]
• 输入: "the table on the right" → 输出: ["the table", "right", "<img>"]
• 输入: "the vase on top of the cabinet" → 输出: ["the vase", "top", "the cabinet"]
• 输入: "the man to the left of the car" → 输出: ["the man", "left", "the car"]
• 输入: "a red car" → 输出: null
• 输入: "The carpet between the sofa and coffee table" → ["The carpet", "between", "the sofa and coffee table"]
• 输入: "the man to the left of the car and next to the tree" → [["the man", "left", "car"], ["the man", "next to", "tree"]]
• 输入: "person top left" → 输出: ["person", "top left", "<img>"]
• 输入: "sign bottom right corner" → 输出: ["sign", "bottom right", "<img>"] 
• 输入: "chair middle left" → 输出: ["chair", "middle left", "<img>"]
• 输入: "rigth person" → 输出: ["person", "right", "<img>"]
• 输入: "person in middl" → 输出: ["person", "middle", "<img>"]
• 输入: "lft side car" → 输出: ["car", "left", "<img>"]

要求:
- 严格只处理显式的空间关系（即输入中必须包含规则中列举的空间关系词）。
- 严格根据语法主语提取三元组。一个主语可能对应多个空间关系。
- 对于有错误的输入，首先尝试纠正和推断最可能的空间关系含义。
- 只有当完全无法识别任何方位关系时，才返回null。
- 输出必须且只能是以下两种规范格式之一：
    * 一个三元组列表: ["主语", "相对方位", "参考对象"]
    * 多个三元组的列表: [["主语", "相对方位", "参考对象"], ["主语", "相对方位", "参考对象"], ...] 
    * 若无空间关系，返回: null
- 不要添加任何其他解释性文字。

输入句子或短语: {}
"""