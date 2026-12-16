include "normalize";
select(.kind=="FunctionTemplateDecl" and (.name=="rms_single_row" or .name=="rms_looped"))
| [.inner[] | select(.kind=="FunctionDecl" and ([.inner[]?.kind]|index("TemplateArgument")|not))]
| if length==1 then .[0]|node else error("ambiguous MLX primary template") end
