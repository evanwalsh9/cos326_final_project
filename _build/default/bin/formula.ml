(* Thin wrapper around Z3, hiding the context argument and separating the
   sorts we use into distinct OCaml types.

   This is the ONLY module in the project that opens Z3.  If you find
   yourself wanting to write Z3.Something elsewhere, add the operation you
   need here instead. *)

open Z3

(* The one context every term in the program lives in.  Z3 requires that
   expressions combined with one another come from the same context, so
   fixing a single global one removes a whole class of mistakes -- and
   removes the ctx argument from every constructor below. *)
let ctx : context = mk_context []

(* All three types are Z3 expressions underneath.  The .mli keeps them
   abstract and therefore distinct, so client code cannot accidentally
   compare an IP address to a port number: that is now a type error rather
   than a Z3 sort error discovered at run time. *)
type formula = Expr.expr
type integer = Expr.expr
type bits    = Expr.expr

(* Width of the bitvectors we use: IPv4 addresses are 32 bits. *)
let word = 32

(* ------------------------------------------------------------------ *)
(* Variables and literals *)

let bool_const (name : string) : formula = Boolean.mk_const_s ctx name
let int_const  (name : string) : integer = Arithmetic.Integer.mk_const_s ctx name
let bits_const (name : string) : bits    = BitVector.mk_const_s ctx name word

let tru : formula = Boolean.mk_true ctx
let fls : formula = Boolean.mk_false ctx

let int (n : int) : integer = Arithmetic.Integer.mk_numeral_i ctx n

(* OCaml's int32 is signed but an address is an unsigned pattern of 32
   bits, so mask into an int64 before handing Z3 the decimal numeral. *)
let bits (n : int32) : bits =
  let unsigned = Int64.logand (Int64.of_int32 n) 0xFFFFFFFFL in
  BitVector.mk_numeral ctx (Int64.to_string unsigned) word

(* ------------------------------------------------------------------ *)
(* Connectives *)

let not (f : formula) : formula = Boolean.mk_not ctx f
let ands (fs : formula list) : formula = Boolean.mk_and ctx fs
let ors  (fs : formula list) : formula = Boolean.mk_or ctx fs
let ite (c : formula) (t : formula) (e : formula) : formula =
  Boolean.mk_ite ctx c t e

let ( &&& ) (f : formula) (g : formula) : formula = Boolean.mk_and ctx [ f; g ]
let ( ||| ) (f : formula) (g : formula) : formula = Boolean.mk_or ctx [ f; g ]
let ( ==> ) (f : formula) (g : formula) : formula = Boolean.mk_implies ctx f g
let ( <=> ) (f : formula) (g : formula) : formula = Boolean.mk_iff ctx f g

(* ------------------------------------------------------------------ *)
(* Arithmetic *)

(* Z3's addition is n-ary, so the binary operator passes a two-element
   list. *)
let ( +. ) (x : integer) (y : integer) : integer =
  Arithmetic.mk_add ctx [ x; y ]

(* ------------------------------------------------------------------ *)
(* Comparisons and bitvector operations *)

let ( =. )  (x : integer) (y : integer) : formula = Boolean.mk_eq ctx x y
let ( <. )  (x : integer) (y : integer) : formula = Arithmetic.mk_lt ctx x y
let ( <=. ) (x : integer) (y : integer) : formula = Arithmetic.mk_le ctx x y
let ( >. )  (x : integer) (y : integer) : formula = Arithmetic.mk_gt ctx x y
let ( >=. ) (x : integer) (y : integer) : formula = Arithmetic.mk_ge ctx x y

let bits_and (x : bits) (y : bits) : bits    = BitVector.mk_and ctx x y
let bits_eq  (x : bits) (y : bits) : formula = Boolean.mk_eq ctx x y

let to_string (f : formula) : string = Expr.to_string f

(* ------------------------------------------------------------------ *)
(* Solving *)

type model = Model.model

type result =
  | Satisfiable of model
  | Unsatisfiable
  | Unknown

(* A solver is a bag of assertions that we can ask Z3 about.  We make a
   fresh one for each question; a longer-lived solver would let us add
   assertions incrementally and reuse the work done for earlier questions,
   at the cost of a more complicated interface. *)
let check (fs : formula list) : result =
  let solver = Solver.mk_solver ctx None in
  Solver.add solver fs;
  match Solver.check solver [] with
  | Solver.UNSATISFIABLE -> Unsatisfiable
  | Solver.UNKNOWN       -> Unknown
  | Solver.SATISFIABLE -> (
      match Solver.get_model solver with
      | Some model -> Satisfiable model
      | None       -> Unknown)

(* [Model.eval] returns [None] only when the term cannot be evaluated.
   Its boolean argument asks Z3 to *complete* the model: to pick values
   for any variables it did not need to constrain.  See the .mli for why
   [satisfies] and [value_of_bool] answer that question differently. *)
let satisfies (model : model) (f : formula) : bool =
  match Model.eval model f true with
  | Some value -> Boolean.is_true value
  | None       -> false

let value_of_bool (model : model) (f : formula) : bool option =
  match Model.eval model f false with
  | None -> None
  | Some value ->
    if Boolean.is_true value then Some true
    else if Boolean.is_false value then Some false
    else None                       (* left unconstrained: either value works *)

let value_of_int (model : model) (x : integer) : int option =
  match Model.eval model x true with
  | None   -> None
  | Some e -> (try Some (int_of_string (Expr.to_string e)) with _ -> None)

(* Z3 prints bitvector numerals as "#xHH..", "#bBB.." or plain decimal. *)
let int64_of_bv_numeral (e : Expr.expr) : int64 =
  let s = Expr.to_string e in
  if String.length s >= 2 && s.[0] = '#' then
    match s.[1] with
    | 'x' -> Int64.of_string ("0x" ^ String.sub s 2 (String.length s - 2))
    | 'b' ->
      String.fold_left
        (fun acc c -> Int64.add (Int64.mul acc 2L) (if c = '1' then 1L else 0L))
        0L (String.sub s 2 (String.length s - 2))
    | _ -> Int64.of_string s
  else
    Int64.of_string s

let value_of_bits (model : model) (x : bits) : int32 option =
  match Model.eval model x true with
  | None   -> None
  | Some e -> (try Some (Int64.to_int32 (int64_of_bv_numeral e)) with _ -> None)


(* Solver data type/structure *)
(* different than A5 -> can pass solver reference to keycheck *)

type solver = Solver.solver

let solver (rules : formula list) : solver =
  let s = Solver.mk_solver ctx None in
  Solver.add s rules;
  s

type assumed =
  | Consistent
  | Conflict of int list
  | Gave_up

let check_assuming (s : solver) (assumptions : formula list) : assumed =
  match Solver.check s assumptions with
  | Solver.SATISFIABLE   -> Consistent
  | Solver.UNKNOWN       -> Gave_up
  | Solver.UNSATISFIABLE ->
    let core = Solver.get_unsat_core s in
    let in_core a = List.exists (fun c -> Expr.equal c a) core in
    let indexed = List.mapi (fun i a -> (i, a)) assumptions in
    Conflict
      (List.filter_map (fun (i, a) -> if in_core a then Some i else None) indexed)
