source_filename = "sample"

@shared_const = private unnamed_addr constant i32 40
@main = alias i32 (), ptr @entry_impl

define private fastcc i32 @helper_a(i32 %x) {
  %c = load i32, ptr @shared_const
  %r = add i32 %x, %c
  ret i32 %r
}

define private fastcc i32 @helper_b(i32 %x) {
  %1 = add i32 %x, 1
  %2 = mul i32 %1, 2
  ret i32 %2
}

define private fastcc i32 @helper_b_dup(i32 %x) {
  %1 = add i32 %x, 1
  %2 = mul i32 %1, 2
  ret i32 %2
}

define private i32 @entry_impl() {
  %a = call fastcc i32 @helper_a(i32 2)
  %b = call fastcc i32 @helper_b(i32 0)
  %c = call fastcc i32 @helper_b_dup(i32 0)
  %s1 = add i32 %a, %b
  %s2 = add i32 %s1, %c
  %res = sub i32 %s2, 46
  ret i32 %res
}
