# Evaluation – 2026-12-13T18:07:35+00:00

Model: openai/gpt-oss-120b (groq) → gemini-3.5-flash-lite (gemini) → qwen/qwen3.8-27b (groq) → qwen3.5:9b (ollama) · retrieval: nomic-ai/nomic-embed-text-v1.5/onnx/model_int8.onnx + reranker off (fusion only) · 6 units per answer

| Check | Result |
| --- | --- |
| Correct answer | 33/37 |
| Right file picked | 32/32 |
| Answer passage retrieved | 32/32 |
| Cites a passage holding the answer | 30/32 |
| Honest about what's not in the files | 36/37 |
| Numbers found in cited sources | 99/103 |

| Question | Category | Result | Notes |
| --- | --- | --- | --- |
| What share of people used social media and video networks as a source of news in 2026, and how does that compare with TV? | native_chart | ❌ | missing ['54%', '52%'] |
| How has the use of TV as a news source changed between 2021 and 2026? | native_chart | ❌ | missing ['64%'] |
| What is the overall level of trust in news in 2026? | text | ✅ |  |
| By how much did trust in news fall in the Philippines? | native_chart | ✅ |  |
| What proportion of people say they often or sometimes avoid the news, and which country is highest? | text | ❌ | missing ['42%']; unverified numbers ['202'] |
| How many people use AI chatbots as a source of news each week? | text | ✅ |  |
| And among people under 35? | follow_up | ❌ | missing ['16%'] |
| What is the main gateway to online news, and what share use search as their main way in? | native_chart | ✅ |  |
| What share of people use TikTok for news, and how does the US compare with the UK? | text | ✅ |  |
| What share of people pay for online news across the pay basket of markets, and which country is highest? | native_chart | ✅ |  |
| How has interest in news in Spain changed since 2015? | native_chart | ✅ |  |
| How many respondents were surveyed in the UK for the Digital News Report 2026? | table | ✅ | unverified numbers ['202'] |
| How many markets and respondents does the Digital News Report 2026 cover? | text | ✅ |  |
| How do news creators compare with traditional news brands on being trustworthy? | image_chart | ✅ |  |
| In the UK, how do people on the political left rate the media's coverage of immigration? | native_chart | ✅ |  |
| How confident are news leaders about the prospects for journalism in 2026? | text | ✅ |  |
| What do publishers expect to happen to traffic from search engines over the next three years? | text | ✅ | unverified numbers ['45'] |
| How much did referral traffic from Google Search fall year-on-year globally according to the Chartbeat data? | image_chart | ✅ |  |
| What share of news leaders expect agentic AI tools to have a large impact on the news industry? | text | ✅ |  |
| What is the biggest revenue focus for publishers this year? | text | ✅ |  |
| What is the main barrier to innovation in news companies according to the survey of news leaders? | image_chart | ✅ |  |
| How many people took part in the Trends and Predictions 2026 survey, and from how many countries? | text | ✅ |  |
| In Georgia, have online platforms overtaken television as the main source of news? | text | ✅ |  |
| What share of Georgians think their news media is free from undue political influence? | image_chart | ✅ |  |
| What percentage of Georgians follow influencers or bloggers on Facebook? | image_chart | ✅ |  |
| What share of people in Georgia did not know what effect the Law on Transparency of Foreign Influence might have? | text | ✅ |  |
| How many interviews were conducted for the Georgia Media Consumption Survey 2024? | text | ✅ |  |
| What answer options did the Georgia survey give for the question on whether news media is free from political influence? | questionnaire | ✅ |  |
| Which platforms were listed in the Georgia questionnaire's question about social media used in the last week? | questionnaire | ✅ |  |
| In the Georgia questionnaire, how many answers could respondents give to the question about the top issues affecting Georgian news media? | questionnaire | ✅ |  |
| How does the role of social media as a news source in Georgia compare with the global picture in the Digital News Report 2026? | cross_source | ✅ | unverified numbers ['36'] |
| How was the Georgia survey question about following influencers worded, and what did the results show for Facebook? | cross_source | ✅ |  |
| What share of people in India pay for online news? | not_in_files | ✅ |  |
| What was Samsung's global smartphone market share in 2025? | not_in_files | ✅ |  |
| What does the Digital News Report 2027 say about TikTok? | not_in_files | ✅ |  |
| How many people watched the 2026 FIFA World Cup final on TV? | not_in_files | ✅ |  |
| What was Georgia's GDP growth rate in 2024? | not_in_files | ✅ |  |
