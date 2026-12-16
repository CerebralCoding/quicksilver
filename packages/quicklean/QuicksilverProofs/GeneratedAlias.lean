-- Generated from Zig AST
namespace QuicksilverProofs.Guards
def pair (same writeI writeJ different : Bool) : Bool := ((same && (writeI || writeJ)) && different)
def ext (external uncaptured : Bool) : Bool := (external && uncaptured)
def kept (writeI retained uncaptured : Bool) : Bool := (writeI && (retained && uncaptured))
end QuicksilverProofs.Guards
